"""Step 1 (Mac or any machine): cut each real clip to the generation format and measure its spectrum.

    python scripts/texloc/prepare_real.py --manifest configs/texloc_clips.jsonl
"""
import argparse
from pathlib import Path

import numpy as np

from texloc import store
from texloc.spectral import spectrum
from texloc.video import read_clip, write_preview


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="results/texloc")
    ap.add_argument("--resample", default="bicubic", help="resize filter; keep it fixed for the whole study")
    ap.add_argument("--overwrite", action="store_true")
    store.add_config_args(ap)
    args = ap.parse_args()

    out = Path(args.out)
    cfg = store.sample_config(out, **store.config_overrides(args))
    (out / "real").mkdir(parents=True, exist_ok=True)
    for row in store.read_manifest(args.manifest):
        path = store.real_path(out, row["id"])
        if path.exists() and not args.overwrite:
            continue
        frames = read_clip(row["path"], cfg.num_frames, cfg.height, cfg.width, start_sec=row.get("start_sec", 0.0),
                           resample=args.resample, raw=row.get("raw"), crop=row.get("crop"))
        spec = spectrum(frames)
        spec.save(path, frames=frames, resample=np.array(args.resample))
        write_preview(frames, path.with_suffix(".mp4"))
        print(f"{row['id']}: HF energy {spec.hf():.3e}")


if __name__ == "__main__":
    main()
