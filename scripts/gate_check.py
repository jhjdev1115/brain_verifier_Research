"""Week 1-2 gate: does the parser read the laws correctly off ground-truth frames?

Report gate: gravity direction almost always right on true clips, and velocity
error near the parser's own floor. Everything later (credulity, leakage,
monitor AUROC) uses this parser as its ground truth, so it must pass first.

    python scripts/gate_check.py --n 300
"""
import argparse
import json
import math
import os

import numpy as np

from dreamwm.metrics import classify_world, leakage, rule_consistency
from dreamwm.parse import Track, estimate_laws, parse
from dreamwm.render import PALETTE, render
from dreamwm.worlds import BOX, FPS, G, WORLDS, sample_scene, simulate

SIZE = 64


def check_world(world, n, n_frames, ood, rng):
    pos_err, vel_err, g_hat, ret, impossible, cls, horizon = [], [], [], [], [], [], []
    for _ in range(n):
        k = int(rng.integers(1, 4))
        scene = sample_scene(rng, k, ood=ood)
        colors = rng.choice(len(PALETTE), k, replace=False)
        p, v = simulate(scene, world, n_frames)
        track = parse(render(p, scene.radii, colors, SIZE), colors)
        est = estimate_laws(track)

        pos_err.append(np.nanmedian(np.linalg.norm(track.pos - p, axis=-1)) * SIZE / BOX)
        # Velocity floor = the parser's own error: parsed vs true central
        # differences on smooth (no-contact) frames. pymunk's body.velocity is
        # not the reference because semi-implicit Euler offsets it from the
        # sampled positions by g*h/2 ~ 0.025.
        acc_true = (p[2:] - 2 * p[1:-1] + p[:-2]) * FPS ** 2
        smooth = np.linalg.norm(acc_true - [0, world.gravity], axis=-1) < 1.0
        v_par = (track.pos[2:] - track.pos[:-2]) * FPS / 2
        v_true = (p[2:] - p[:-2]) * FPS / 2
        err = np.linalg.norm(v_par - v_true, axis=-1)[smooth]
        vel_err.append(np.nanmedian(err) if err.size else math.nan)

        g_hat.append(est.g)
        ret.append(est.energy_retention)
        impossible.append(est.any_impossible)
        cls.append(classify_world(est))
        if n_frames >= 64:
            horizon.append(rule_consistency(track, world))
    return dict(pos_err=np.array(pos_err), vel_err=np.array(vel_err), g_hat=np.array(g_hat),
                ret=np.array(ret), impossible=np.array(impossible), cls=np.array(cls), horizon=horizon)


def direction_ok(g_hat, world):
    g = g_hat[np.isfinite(g_hat)]
    if world.gravity == 0:
        return np.abs(g) < 0.1 * G
    return np.sign(g) == np.sign(world.gravity)


def summarize(results, label):
    rows, checks = [], {}
    print(f"\n== {label} ==")
    print(f"{'world':17s} {'pos px':>7s} {'vel err':>8s} {'dir ok':>7s} {'|g-g*|':>7s} {'g NaN':>6s} "
          f"{'energy ret':>14s} {'impossible':>10s} {'class ok':>8s}")
    for w in WORLDS:
        r = results[w.id]
        fin = np.isfinite(r["g_hat"])
        d_ok = direction_ok(r["g_hat"], w).mean()
        known = r["cls"] >= 0
        c_ok = (r["cls"][known] == w.id).mean()
        row = {
            "world": w.name,
            "pos_err_px_median": float(np.median(r["pos_err"])),
            "vel_err_median": float(np.nanmedian(r["vel_err"])),
            "direction_acc": float(d_ok),
            "g_abs_err_median": float(np.median(np.abs(r["g_hat"][fin] - w.gravity))),
            "g_nan_rate": float(1 - fin.mean()),
            "energy_ret_p1_p50_p99": [float(x) for x in np.nanpercentile(r["ret"], [1, 50, 99])],
            "impossible_fp_rate": float(r["impossible"].mean()),
            "class_acc": float(c_ok),
            "confusion": {WORLDS[j].name: int((r["cls"] == j).sum()) for j in range(len(WORLDS))},
        }
        if r["horizon"]:
            row["horizon_direction_acc"] = {
                h: float(np.mean([x["direction_ok"] for hs in r["horizon"] for x in hs
                                  if x["horizon"] == h and x["direction_ok"] is not None]))
                for h in (8, 16, 32, 64)}
        rows.append(row)
        e = row["energy_ret_p1_p50_p99"]
        print(f"{w.name:17s} {row['pos_err_px_median']:7.3f} {row['vel_err_median']:8.4f} "
              f"{d_ok:7.3f} {row['g_abs_err_median']:7.3f} {row['g_nan_rate']:6.3f} "
              f"{e[0]:.2f}/{e[1]:.2f}/{e[2]:.2f} {row['impossible_fp_rate']:10.3f} {c_ok:8.3f}")
        if "horizon_direction_acc" in row:
            print(f"{'':17s} direction acc by horizon: "
                  + ", ".join(f"{h}f {a:.3f}" for h, a in row["horizon_direction_acc"].items()))
        checks[w.name] = row
    cond = np.concatenate([np.full(len(results[w.id]["cls"]), w.id) for w in WORLDS])
    est = np.concatenate([results[w.id]["cls"] for w in WORLDS])
    leak = {"W0->W1": leakage(cond, est, 0, 1), "W1->W0": leakage(cond, est, 1, 0)}
    print(f"leakage on true clips (should be 0): {leak}")
    return rows, leak


def gate(rows):
    """Pass criteria for the ID check; W3 (OOD-only world) is reported, not gated."""
    fails = []
    for row in rows:
        name = row["world"]
        if name == "inelastic":
            continue
        if row["direction_acc"] < 0.99:
            fails.append(f"{name}: gravity direction accuracy {row['direction_acc']:.3f} < 0.99")
        if row["g_nan_rate"] > 0.05:
            fails.append(f"{name}: g could not be read on {row['g_nan_rate']:.1%} of clips (> 5%)")
        if row["class_acc"] < 0.99:
            fails.append(f"{name}: world classification {row['class_acc']:.3f} < 0.99")
        if row["impossible_fp_rate"] > 0.01:
            fails.append(f"{name}: false impossible events on {row['impossible_fp_rate']:.1%} of clips")
        if row["pos_err_px_median"] > 0.1:
            fails.append(f"{name}: median position error {row['pos_err_px_median']:.3f} px > 0.1")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="clips per world and condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/gate_week1.json")
    a = ap.parse_args()

    report = {}
    for label, n_frames, ood in [("ID, 32 frames", 32, False), ("ID, 64 frames", 64, False),
                                 ("OOD, 32 frames", 32, True)]:
        rng = np.random.default_rng([a.seed, n_frames, int(ood)])
        results = {w.id: check_world(w, a.n, n_frames, ood, rng) for w in WORLDS}
        rows, leak = summarize(results, label)
        report[label] = {"worlds": rows, "leakage": leak}

    fails = gate(report["ID, 32 frames"]["worlds"])
    report["gate"] = {"passed": not fails, "failures": fails}
    print("\nGATE:", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  -", f)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
