"""Where the week 1-3 experiments read and write their files.

results/texloc/
  real/<id>.npz           real clip: frames (uint8) + spectrum
  vae/<id>.npz            real clip after VAE encode/decode: spectrum (+ frames)
  gen/<id>/seed<s>.npz    generated clip: spectrum (+ frames with --keep-frames)
  gen/<id>/seed<s>_x0.npz decoded x0_hat spectra at captured steps (P3)
  embeddings.pt           cached T5 embeddings
  sample_config.json      size, frames, steps, CFG and shift, fixed by the first step for every later one
  g0_report.{json,md}
Every .npz has an .mp4 preview next to it (lossy, for viewing only).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from texloc.wan import SampleConfig


def sample_config(out: Path, **overrides) -> SampleConfig:
    """The SampleConfig of this results folder: written by the first step, enforced afterwards."""
    overrides = {k: v for k, v in overrides.items() if v is not None}
    path = out / "sample_config.json"
    if path.exists():
        cfg = SampleConfig(**json.loads(path.read_text()))
        clash = {k: v for k, v in overrides.items() if getattr(cfg, k) != v}
        if clash:
            raise SystemExit(f"{path} already fixes {[(k, getattr(cfg, k)) for k in clash]}; use a new --out")
        return cfg
    cfg = SampleConfig(**overrides)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    return cfg


def add_config_args(ap) -> None:
    """Overrides for the first run in a results folder (default: SampleConfig)."""
    for name in ("height", "width", "num_frames", "steps"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=int, default=None)
    for name in ("guidance", "flow_shift"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=float, default=None)


def config_overrides(args) -> dict:
    return {k: getattr(args, k) for k in ("height", "width", "num_frames", "steps", "guidance", "flow_shift")}


def read_manifest(path: str | Path) -> list[dict]:
    """One JSON object per line: id, path, caption, and optionally start_sec, raw, crop, category, license, source."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    for r in rows:
        missing = {"id", "path", "caption"} - r.keys()
        if missing:
            raise ValueError(f"{path}: row {r.get('id')} lacks {sorted(missing)}")
    return rows


def real_path(out: Path, clip_id: str) -> Path:
    return out / "real" / f"{clip_id}.npz"


def vae_path(out: Path, clip_id: str) -> Path:
    return out / "vae" / f"{clip_id}.npz"


def gen_path(out: Path, clip_id: str, seed: int) -> Path:
    return out / "gen" / clip_id / f"seed{seed}.npz"


def x0_path(out: Path, clip_id: str, seed: int) -> Path:
    return out / "gen" / clip_id / f"seed{seed}_x0.npz"
