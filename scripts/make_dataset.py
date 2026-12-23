"""Generate a clip dataset (states only) and save it as .npz.

Example:
    python scripts/make_dataset.py --worlds 0 1 --n 20000 --out data/w01_train.npz
    python scripts/make_dataset.py --worlds 0 1 --n 2000 --seed 1 --out data/w01_val.npz
    python scripts/make_dataset.py --worlds 0 1 --n 2000 --seed 2 --ood --out data/w01_ood.npz
"""
import argparse
import os
import time

from dreamwm.data import generate, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="+", required=True, help="world ids, e.g. 0 1")
    ap.add_argument("--n", type=int, required=True, help="number of clips")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0, help="use a different seed per split")
    ap.add_argument("--ood", action="store_true", help="out-of-distribution radii and speeds")
    ap.add_argument("--switch-prob", type=float, default=0.0, help="chance of a mid-clip rule switch")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    clips = generate(a.n, a.worlds, a.frames, a.seed, a.ood, switch_prob=a.switch_prob)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save(a.out, clips)
    mb = os.path.getsize(a.out) / 1e6
    print(f"{a.n} clips x {a.frames} frames, worlds {a.worlds}, ood={a.ood} "
          f"-> {a.out} ({mb:.1f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
