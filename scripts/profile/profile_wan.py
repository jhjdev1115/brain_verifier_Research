"""Where Wan 2.1 T2V 1.3B spends time and memory while making one clip.

    python scripts/profile/profile_wan.py text  --model <snapshot dir> --out results/profile_mac
    python scripts/profile/profile_wan.py video --model <snapshot dir> --out results/profile_mac
    python scripts/profile/plot_profile.py --dir results/profile_mac

`text` and `video` run as separate processes so the text encoder's memory does not sit under the
generation numbers. Every timed region ends with a device synchronize, so GPU work is charged to
the module that queued it; this adds a little overhead compared with an untimed run.
"""
import argparse
import dataclasses
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch

from texloc import store
from texloc.video import write_preview
from texloc.wan import (MODEL_ID, NEGATIVE_PROMPT, SampleConfig, decode, encode_prompts, load_embeddings,
                        load_pipeline, pick_device, run, save_embeddings, start)


def make_sync(device: str):
    if device.startswith("mps"):
        return torch.mps.synchronize
    if device.startswith("cuda"):
        return torch.cuda.synchronize
    return lambda: None


class MemorySampler(threading.Thread):
    """Process RSS and GPU-allocator memory every `period` seconds, on one clock with the stages."""

    def __init__(self, device: str, period: float = 0.1):
        super().__init__(daemon=True)
        self.device, self.period = device, period
        self.proc = psutil.Process()
        self.t0 = time.perf_counter()
        self.rows: list[tuple[float, int, int]] = []
        self.stop_flag = threading.Event()

    def gpu_bytes(self) -> int:
        if self.device.startswith("mps"):
            return torch.mps.driver_allocated_memory()
        if self.device.startswith("cuda"):
            return torch.cuda.memory_reserved()
        return 0

    def run(self) -> None:
        while not self.stop_flag.is_set():
            self.rows.append((time.perf_counter() - self.t0, self.proc.memory_info().rss, self.gpu_bytes()))
            self.stop_flag.wait(self.period)

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def finish(self) -> dict:
        self.stop_flag.set()
        self.join()
        t, rss, gpu = zip(*self.rows)
        return {"t": list(t), "rss": list(rss), "gpu": list(gpu)}


class Stages:
    def __init__(self, sampler: MemorySampler, sync):
        self.sampler, self.sync, self.rows = sampler, sync, []

    def __call__(self, name: str):
        stages = self

        class _Ctx:
            def __enter__(self):
                stages.sync()
                self.t = stages.sampler.now()

            def __exit__(self, *exc):
                stages.sync()
                end = stages.sampler.now()
                stages.rows.append({"name": name, "start": self.t, "end": end, "seconds": end - self.t})
                print(f"{name}: {end - self.t:.1f}s", flush=True)

        return _Ctx()


class ModuleTimer:
    """Wall time of each call to the named modules, synchronizing the device at both ends."""

    def __init__(self, sync):
        self.sync = sync
        self.calls: dict[str, list[float]] = defaultdict(list)
        self.handles = []

    def attach(self, name: str, module) -> None:
        box = {}

        def pre(mod, args):
            self.sync()
            box["t"] = time.perf_counter()

        def post(mod, args, out):
            self.sync()
            self.calls[name].append(time.perf_counter() - box["t"])

        self.handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def stage_text(args) -> None:
    from transformers import AutoTokenizer, UMT5EncoderModel

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    row = store.read_manifest(args.manifest)[0]
    sampler = MemorySampler("cpu")
    sampler.start()
    stages = Stages(sampler, lambda: None)
    with stages("t5_load"):
        tokenizer = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
        text_encoder = UMT5EncoderModel.from_pretrained(args.model, subfolder="text_encoder", dtype=torch.bfloat16)
    with stages("t5_encode"):
        emb = encode_prompts([row["caption"], NEGATIVE_PROMPT], args.model, device="cpu", tokenizer=tokenizer,
                             text_encoder=text_encoder)
    save_embeddings(out / "embeddings.pt", [row["id"]], emb[:1], emb[1:], [row["caption"]], NEGATIVE_PROMPT)
    (out / "profile_text.json").write_text(json.dumps(
        {"device": "cpu", "clip_id": row["id"], "stages": stages.rows, "memory": sampler.finish()}))


def stage_video(args) -> None:
    out = Path(args.out)
    overrides = {k: v for k, v in store.config_overrides(args).items() if v is not None}
    cfg = SampleConfig(**overrides)
    device = args.device or pick_device()
    sync = make_sync(device)
    emb = load_embeddings(out / "embeddings.pt")
    sampler = MemorySampler(device)
    sampler.start()
    stages = Stages(sampler, sync)

    with stages("load"):
        pipe = load_pipeline(cfg, args.model, device)
    tr = pipe.transformer
    timer = ModuleTimer(sync)
    timer.attach("forward", tr)
    for name in ("rope", "patch_embedding", "condition_embedder", "proj_out"):
        timer.attach(name, getattr(tr, name))
    for i, block in enumerate(tr.blocks):
        timer.attach(f"block{i}", block)
        for part in ("attn1", "attn2", "ffn"):
            timer.attach(f"block{i}.{part}", getattr(block, part))

    step_ends = []

    def on_step(i, t, sigma, latents, v):
        sync()
        step_ends.append(sampler.now())

    with stages("denoise"):
        state = start(pipe, cfg, args.seed, device)
        run(pipe, state, emb["prompt"][:1], emb["negative"], cfg.guidance, on_step=on_step)
    timer.remove()
    with stages("decode"):
        frames = decode(pipe.vae, state.latents)
    with stages("save"):
        np.savez_compressed(out / "clip.npz", frames=frames)
        write_preview(frames, out / "clip.mp4")

    n_blocks = len(tr.blocks)
    (out / "profile_video.json").write_text(json.dumps({
        "device": device, "torch": torch.__version__, "config": dataclasses.asdict(cfg), "seed": args.seed,
        "tokens": int(np.prod([(cfg.num_frames - 1) // 4 + 1, cfg.height // 16, cfg.width // 16])),
        "n_blocks": n_blocks, "stages": stages.rows, "step_ends": step_ends,
        "calls": timer.calls, "memory": sampler.finish()}))
    fwd = sum(timer.calls["forward"])
    blocks = sum(sum(timer.calls[f"block{i}"]) for i in range(n_blocks))
    print(f"forward calls {len(timer.calls['forward'])}, total {fwd:.1f}s, of which blocks {blocks:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["text", "video"])
    ap.add_argument("--out", default="results/profile_mac")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--manifest", default="configs/texloc_clips.jsonl")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    store.add_config_args(ap)
    args = ap.parse_args()
    {"text": stage_text, "video": stage_video}[args.stage](args)


if __name__ == "__main__":
    main()
