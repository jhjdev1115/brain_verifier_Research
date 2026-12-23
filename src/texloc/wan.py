"""Wan 2.1 T2V through diffusers, with a sampling loop we control.

The loop is a copy of WanPipeline's denoising loop (diffusers 0.43) with three additions:
- it can stop after any step and hand back a State (latents + a copy of the scheduler),
  so later runs can branch from a shared prefix instead of starting from noise;
- it reports x0_hat = x_t - sigma_t * v at each step (UniPC's own flow-prediction x0);
- text embeddings come from a cache, so the 11 GB T5 encoder never sits next to the DiT.
tests/test_texloc_wan.py checks that it reproduces WanPipeline exactly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
# Negative prompt from the diffusers Wan example. It contains "blurred details", which pushes
# against blur, so it must stay fixed across every condition (an ablation candidate).
NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)


@dataclass(frozen=True)
class SampleConfig:
    """Fixed for every condition of an experiment. 1.3B values follow the Wan 2.1 README."""

    height: int = 480
    width: int = 832
    num_frames: int = 33  # must be 4k + 1
    steps: int = 50
    guidance: float = 6.0
    flow_shift: float = 8.0


@dataclass
class State:
    """Where a run stands: latents before step `step`, and the scheduler at that point."""

    latents: torch.Tensor
    scheduler: object
    step: int

    def branch(self) -> State:
        return State(self.latents.clone(), copy.deepcopy(self.scheduler), self.step)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_scheduler(flow_shift: float):
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True,
                                   num_train_timesteps=1000, flow_shift=flow_shift)


def load_pipeline(cfg: SampleConfig, model_id: str = MODEL_ID, device: str | None = None,
                  dtype: torch.dtype = torch.bfloat16):
    """DiT in bf16, VAE in fp32 (as the diffusers example does), no text encoder."""
    from diffusers import AutoencoderKLWan, WanPipeline

    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, text_encoder=None, tokenizer=None, dtype=dtype)
    pipe.scheduler = make_scheduler(cfg.flow_shift)
    return pipe.to(device or pick_device())


@torch.no_grad()
def encode_prompts(texts: list[str], model_id: str = MODEL_ID, device: str = "cpu",
                   dtype: torch.dtype = torch.bfloat16, batch: int = 8, tokenizer=None,
                   text_encoder=None) -> torch.Tensor:
    """T5 embeddings exactly as WanPipeline makes them: (N, 226, 4096). Runs fine on CPU."""
    from diffusers import WanPipeline
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = text_encoder or UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder", dtype=dtype)
    text_encoder.to(device).eval()
    shim = SimpleNamespace(tokenizer=tokenizer, text_encoder=text_encoder, _execution_device=torch.device(device))
    out = [WanPipeline._get_t5_prompt_embeds(shim, prompt=texts[i:i + batch], device=device, dtype=dtype).cpu()
           for i in range(0, len(texts), batch)]
    return torch.cat(out)


def save_embeddings(path: str | Path, ids: list[str], prompts: torch.Tensor, negative: torch.Tensor,
                    texts: list[str], negative_text: str) -> None:
    torch.save({"ids": ids, "prompt": prompts, "negative": negative, "texts": texts,
                "negative_text": negative_text}, path)


def load_embeddings(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def start(pipe, cfg: SampleConfig, seed: int, device: str | torch.device | None = None) -> State:
    """Initial noise from a CPU generator, so a seed gives the same noise on every machine."""
    device = device or pipe.transformer.device
    scheduler = copy.deepcopy(pipe.scheduler)
    scheduler.set_timesteps(cfg.steps, device=device)
    scheduler.set_begin_index(0)
    latents = pipe.prepare_latents(1, pipe.transformer.config.in_channels, cfg.height, cfg.width, cfg.num_frames,
                                   torch.float32, device, torch.Generator("cpu").manual_seed(seed))
    return State(latents, scheduler, 0)


StepHook = Callable[[int, torch.Tensor, float, torch.Tensor, torch.Tensor], None]


@torch.no_grad()
def run(pipe, state: State, prompt_embeds: torch.Tensor, negative_embeds: torch.Tensor, guidance: float,
        until: int | None = None, on_step: StepHook | None = None) -> State:
    """Denoise from state.step up to (not including) step `until`. Mutates and returns the state.

    on_step(i, t, sigma, latents, v) is called before each scheduler step; the model's clean
    estimate at that step is latents - sigma * v.
    """
    transformer, scheduler, latents = pipe.transformer, state.scheduler, state.latents
    dtype = transformer.dtype
    prompt_embeds = prompt_embeds.to(latents.device, dtype)
    negative_embeds = negative_embeds.to(latents.device, dtype)
    timesteps = scheduler.timesteps
    end = len(timesteps) if until is None else until
    for i in range(state.step, end):
        t = timesteps[i]
        x_in = latents.to(dtype)
        ts = t.expand(latents.shape[0])
        v = transformer(hidden_states=x_in, timestep=ts, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        if guidance > 1.0:
            v_neg = transformer(hidden_states=x_in, timestep=ts, encoder_hidden_states=negative_embeds,
                                return_dict=False)[0]
            v = v_neg + guidance * (v - v_neg)
        if on_step is not None:
            on_step(i, t, float(scheduler.sigmas[i]), latents, v)
        latents = scheduler.step(v, t, latents, return_dict=False)[0]
    state.latents, state.step = latents, end
    return state


def x0_hat(latents: torch.Tensor, v: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flow-matching clean estimate, as UniPC computes it: x_t - sigma_t * v."""
    return latents.float() - sigma * v.float()


def to_uint8(video: torch.Tensor) -> np.ndarray:
    """VAE output (1, 3, T, H, W) in [-1, 1] -> (T, H, W, 3) uint8, rounded like a saved video."""
    x = ((video[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 3, 0).cpu().numpy()


def _denormalize(vae, latents: torch.Tensor) -> torch.Tensor:
    z = latents.to(vae.device, vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(z)
    return z * std + mean


@torch.no_grad()
def decode(vae, latents: torch.Tensor) -> np.ndarray:
    """Model-space latents -> (T, H, W, 3) uint8 frames, as WanPipeline decodes them."""
    return to_uint8(vae.decode(_denormalize(vae, latents), return_dict=False)[0])


@torch.no_grad()
def vae_roundtrip(vae, frames: np.ndarray) -> np.ndarray:
    """Encode and decode a real clip (T = 4k + 1 frames) with the posterior mode: what the VAE alone loses."""
    x = torch.from_numpy(frames).to(vae.device, vae.dtype).permute(3, 0, 1, 2)[None] / 127.5 - 1.0
    z = vae.encode(x).latent_dist.mode()
    return to_uint8(vae.decode(z, return_dict=False)[0])
