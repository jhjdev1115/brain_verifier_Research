"""G0 (week 3): read every measured spectrum and decide what to fix and over which denoising windows.

    python scripts/texloc/g0_report.py
"""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from texloc import store
from texloc.judge import Thresholds, g0_decision, judge_p1, judge_p2, judge_p3, report_markdown
from texloc.spectral import DEFAULT_CUTOFF, Spectrum


def load_hf(out: Path, cutoff: float):
    real, vae, gen, curves = {}, {}, {}, []
    for p in sorted((out / "real").glob("*.npz")):
        clip_id = p.stem
        seeds = [s for s in sorted((out / "gen" / clip_id).glob("seed*.npz")) if not s.stem.endswith("_x0")]
        if not seeds or not store.vae_path(out, clip_id).exists():
            print(f"skipping {clip_id}: missing VAE or generated clips")
            continue
        real[clip_id] = float(Spectrum.load(p).hf(cutoff))
        vae[clip_id] = float(Spectrum.load(store.vae_path(out, clip_id)).hf(cutoff))
        gen[clip_id] = np.array([Spectrum.load(s).hf(cutoff) for s in seeds])
        for x0 in sorted((out / "gen" / clip_id).glob("seed*_x0.npz")):
            with np.load(x0) as f:
                spec = Spectrum(f["spec_sums"], f["spec_counts"])
                final = Spectrum(f["final_sums"], f["spec_counts"])
                curves.append({"steps": f["steps"], "timesteps": f["timesteps"], "hf": spec.hf(cutoff),
                               "final_hf": float(final.hf(cutoff))})
    return real, vae, gen, curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/texloc")
    ap.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF, help="cycles/pixel, a multiple of 1/128")
    args = ap.parse_args()

    out = Path(args.out)
    th = Thresholds()
    real, vae, gen, curves = load_hf(out, args.cutoff)
    if len(gen) < 2 or not curves:
        raise SystemExit("need at least 2 prompts with real, VAE and generated clips, and one x0 capture")
    p1, p2, p3 = judge_p1(gen, vae, th), judge_p2(real, vae, gen, th), judge_p3(curves, th)
    g0 = g0_decision(p1, p2, p3)
    result = {"cutoff": args.cutoff, "thresholds": dataclasses.asdict(th), "p1": p1, "p2": p2, "p3": p3, "g0": g0}
    (out / "g0_report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (out / "g0_report.md").write_text(report_markdown(p1, p2, p3, g0, th, args.cutoff), encoding="utf-8")
    print(f"P1 {p1['verdict']}, P2 {p2['target']} (VAE share {p2['vae_share']:.2f}), "
          f"P3 boundaries at steps {p3['boundary_steps']} -> target {g0['target']}")
    print(f"report: {out / 'g0_report.md'}")


if __name__ == "__main__":
    main()
