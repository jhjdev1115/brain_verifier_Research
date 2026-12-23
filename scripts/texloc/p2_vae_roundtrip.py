"""P2 (Mac or GPU): pass each prepared real clip through the Wan VAE and measure what it loses.

    python scripts/texloc/p2_vae_roundtrip.py
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from texloc import store
from texloc.spectral import Spectrum, log_hf_ratio, spectrum
from texloc.video import write_preview
from texloc.wan import MODEL_ID, pick_device, vae_roundtrip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/texloc")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from diffusers import AutoencoderKLWan

    device = args.device or pick_device()
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", dtype=torch.float32).to(device).eval()
    out = Path(args.out)
    (out / "vae").mkdir(parents=True, exist_ok=True)
    for real in sorted((out / "real").glob("*.npz")):
        path = store.vae_path(out, real.stem)
        if path.exists() and not args.overwrite:
            continue
        t0 = time.time()
        with np.load(real) as f:
            frames = f["frames"]
        rec = vae_roundtrip(vae, frames)
        spec = spectrum(rec)
        spec.save(path, **({"frames": rec} if args.keep_frames else {}))
        write_preview(rec, path.with_suffix(".mp4"))
        loss = -log_hf_ratio(spec, Spectrum.load(real))
        print(f"{real.stem}: VAE loses ln(E_real/E_vae) = {loss:.3f} of HF energy ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
