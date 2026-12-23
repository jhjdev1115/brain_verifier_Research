"""Tiny random Wan models: checks the sampler, x0_hat, branching, hooks and VAE helpers on CPU."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel  # noqa: E402

from texloc.intervene import GridIntervention, block_groups  # noqa: E402
from texloc.wan import (SampleConfig, decode, encode_prompts, make_scheduler, run, start,  # noqa: E402
                        vae_roundtrip, x0_hat)

CFG = SampleConfig(height=32, width=32, num_frames=9, steps=8, guidance=5.0, flow_shift=8.0)
TEXT_DIM = 32


@pytest.fixture(scope="module")
def pipe():
    torch.manual_seed(0)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=TEXT_DIM, freq_dim=256, ffn_dim=32, num_layers=6, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=32).eval()
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True]).eval()
    return WanPipeline(tokenizer=None, text_encoder=None, transformer=transformer, vae=vae,
                       scheduler=make_scheduler(CFG.flow_shift))


@pytest.fixture(scope="module")
def embeds():
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 10, TEXT_DIM, generator=g), torch.randn(1, 10, TEXT_DIM, generator=g)


def sample(pipe, embeds, seed=3, **kw):
    pos, neg = embeds
    return run(pipe, start(pipe, CFG, seed), pos, neg, CFG.guidance, **kw)


def test_sampler_reproduces_wan_pipeline(pipe, embeds):
    pos, neg = embeds
    ref = pipe(prompt_embeds=pos, negative_prompt_embeds=neg, height=CFG.height, width=CFG.width,
               num_frames=CFG.num_frames, num_inference_steps=CFG.steps, guidance_scale=CFG.guidance,
               generator=torch.Generator("cpu").manual_seed(3), output_type="latent").frames
    torch.testing.assert_close(sample(pipe, embeds).latents, ref, rtol=0, atol=0)


def test_branching_from_a_saved_state_matches_one_run(pipe, embeds):
    full = sample(pipe, embeds).latents
    pos, neg = embeds
    prefix = sample(pipe, embeds, until=4)
    branch = prefix.branch()
    for s in (prefix, branch):
        torch.testing.assert_close(run(pipe, s, pos, neg, CFG.guidance).latents, full, rtol=0, atol=0)


def test_x0_hat_is_unipc_flow_prediction(pipe, embeds):
    pos, neg = embeds
    state = start(pipe, CFG, 3)
    checked = []

    def hook(i, t, sigma, latents, v):
        if i >= 1:  # the scheduler knows its step index after the first step
            ref = state.scheduler.convert_model_output(v, sample=latents)
            torch.testing.assert_close(x0_hat(latents, v, sigma), ref.float(), rtol=1e-5, atol=1e-5)
            checked.append(i)

    run(pipe, state, pos, neg, CFG.guidance, on_step=hook)
    assert checked == list(range(1, CFG.steps))


def forward(model, t):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 16, 3, 4, 4, generator=g)
    txt = torch.randn(1, 10, TEXT_DIM, generator=g)
    with torch.no_grad():
        return model(hidden_states=x, timestep=torch.tensor([t]), encoder_hidden_states=txt, return_dict=False)[0]


def test_grid_intervention_scales_a_block_group_inside_its_window(pipe):
    model = pipe.transformer
    base = forward(model, 500.0)
    with GridIntervention(model).add(model.blocks, 2, 5, 1.0):
        torch.testing.assert_close(forward(model, 500.0), base, rtol=1e-5, atol=1e-5)
    with GridIntervention(model).add(model.blocks, 2, 5, 0.0):  # alpha = 0 deletes the group
        out0 = forward(model, 500.0)
    pruned = copy.deepcopy(model)
    pruned.blocks = torch.nn.ModuleList([b for i, b in enumerate(pruned.blocks) if not 2 <= i < 5])
    torch.testing.assert_close(out0, forward(pruned, 500.0), rtol=1e-5, atol=1e-5)
    with GridIntervention(model).add(model.blocks, 2, 5, 1.5, t_lo=0, t_hi=300):
        assert torch.equal(forward(model, 500.0), base)
        assert not torch.allclose(forward(model, 200.0), forward(pruned, 200.0))
    assert torch.equal(forward(model, 500.0), base)  # hooks removed on exit
    assert block_groups(30, 6)[-1] == (25, 30)


def test_intervention_leaves_steps_before_its_window_alone(pipe, embeds):
    ts = start(pipe, CFG, 3).scheduler.timesteps
    t_hi = float(ts[3] + ts[4]) / 2  # steps 4.. are inside the window
    with GridIntervention(pipe.transformer).add(pipe.transformer.blocks, 3, 6, 1.5, t_lo=0, t_hi=t_hi):
        early = sample(pipe, embeds, until=4).latents
        full = sample(pipe, embeds).latents
    torch.testing.assert_close(early, sample(pipe, embeds, until=4).latents, rtol=0, atol=0)
    assert not torch.allclose(full, sample(pipe, embeds).latents)


def test_decode_and_vae_roundtrip_give_uint8_frames(pipe, embeds):
    frames = decode(pipe.vae, sample(pipe, embeds).latents)
    assert frames.shape == (CFG.num_frames, CFG.height, CFG.width, 3) and frames.dtype == np.uint8
    rec = vae_roundtrip(pipe.vae, frames)
    assert rec.shape == frames.shape and rec.dtype == np.uint8


def test_encode_prompts_pads_like_wan():
    from transformers import UMT5Config, UMT5EncoderModel

    class WordTokenizer:  # one token per word; enough to exercise WanPipeline's padding logic
        def __call__(self, prompts, max_length, **kwargs):
            ids = torch.zeros(len(prompts), max_length, dtype=torch.long)
            for k, p in enumerate(prompts):
                n = min(len(p.split()), max_length)
                ids[k, :n] = torch.arange(1, n + 1)
            return SimpleNamespace(input_ids=ids, attention_mask=(ids > 0).long())

    torch.manual_seed(0)
    enc = UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=TEXT_DIM, d_kv=8, d_ff=64, num_layers=1, num_heads=2))
    emb = encode_prompts(["a red wool sweater", "skin pores"], tokenizer=WordTokenizer(), text_encoder=enc,
                         dtype=torch.float32, batch=1)
    assert emb.shape == (2, 226, TEXT_DIM)
    assert emb[0, :4].abs().sum() > 0 and emb[0, 4:].abs().sum() == 0 and emb[1, 2:].abs().sum() == 0
