"""P1 + P3 (RTX 5070): generate each caption with several seeds; record decoded x0_hat for P3.

    python scripts/texloc/p1_generate.py --seeds 10
    python scripts/texloc/p1_generate.py --limit 1 --seeds 1   # timing check first

Resumable: clips already on disk are skipped. About 3 min per clip on a 5070 (estimate).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from texloc import store
from texloc.spectral import Spectrum, spectrum
from texloc.video import write_preview
from texloc.wan import MODEL_ID, decode, load_embeddings, load_pipeline, run, start, x0_hat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/texloc")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--x0-seeds", type=int, default=1, help="record x0_hat for the first N seeds of each prompt")
    ap.add_argument("--x0-every", type=int, default=5, help="capture x0_hat every k steps (and the last step)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--keep-frames", action="store_true", help="also store lossless frames (~25 MB per clip)")
    ap.add_argument("--device", default=None)
    store.add_config_args(ap)
    args = ap.parse_args()

    out = Path(args.out)
    cfg = store.sample_config(out, **store.config_overrides(args))
    emb = load_embeddings(out / "embeddings.pt")
    pipe = load_pipeline(cfg, args.model, args.device)
    device = pipe.transformer.device
    ids = emb["ids"][: args.limit]
    todo = [(i, s) for i in range(len(ids)) for s in range(args.seeds)
            if not store.gen_path(out, ids[i], s).exists()]
    print(f"{len(todo)} clips to generate on {device}")
    t_start = time.time()
    for n, (i, seed) in enumerate(todo, 1):
        clip_id = ids[i]
        path = store.gen_path(out, clip_id, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        capture = seed < args.x0_seeds
        x0s, steps, tss = [], [], []

        def hook(step, t, sigma, latents, v):
            if capture and (step % args.x0_every == 0 or step == cfg.steps - 1):
                x0s.append(x0_hat(latents, v, sigma).cpu())
                steps.append(step)
                tss.append(float(t))

        state = start(pipe, cfg, seed, device)
        run(pipe, state, emb["prompt"][i:i + 1], emb["negative"], cfg.guidance, on_step=hook)
        frames = decode(pipe.vae, state.latents)
        spec = spectrum(frames)
        if capture:
            x0_specs = [spectrum(decode(pipe.vae, z.to(device))) for z in x0s]
            Spectrum.stack(x0_specs).save(store.x0_path(out, clip_id, seed), steps=np.array(steps),
                                          timesteps=np.array(tss), final_sums=spec.sums)
        spec.save(path, seed=np.array(seed), **({"frames": frames} if args.keep_frames else {}))
        write_preview(frames, path.with_suffix(".mp4"))
        per_clip = (time.time() - t_start) / n
        print(f"[{n}/{len(todo)}] {clip_id} seed {seed}: HF {spec.hf():.3e}, "
              f"{per_clip / 60:.1f} min/clip, {per_clip * (len(todo) - n) / 3600:.1f} h left")
        if device.type == "cuda" and n == 1:
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
