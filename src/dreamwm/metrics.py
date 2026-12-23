"""Metrics for the pilot (report section "지표").

Rule labels come from the frame parser (parse.py), never from a learned
monitor, so monitors can be scored against an independent ground truth.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

from .parse import LawEstimate, Track, estimate_laws
from .worlds import G, WORLDS, World

ELASTIC_CUT = 0.85   # energy retention below this reads as an inelastic world


# --- reading a rollout's laws -------------------------------------------------

def classify_world(est: LawEstimate, candidates=WORLDS) -> int:
    """Id of the candidate world whose laws best match the estimate, -1 if unknown.

    Distance is |g_hat - g| / G, plus 1 when the estimated energy retention
    disagrees with the world being elastic or inelastic.
    """
    if not math.isfinite(est.g):
        return -1
    inelastic = math.isfinite(est.energy_retention) and est.energy_retention < ELASTIC_CUT
    known = math.isfinite(est.energy_retention)

    def dist(w: World) -> float:
        d = abs(est.g - w.gravity) / G
        if known and inelastic != (w.restitution < 1.0):
            d += 1.0
        return d

    return min(candidates, key=dist).id


def violates(est: LawEstimate, world: World, candidates=WORLDS) -> bool:
    """True if the rollout broke its own world's rules: wrong laws or an impossible event."""
    return est.any_impossible or classify_world(est, candidates) not in (world.id, -1)


def rule_consistency(track: Track, world: World, horizons=(8, 16, 32, 64)) -> list[dict]:
    """Law error of a rollout measured on its first h frames, for each horizon h."""
    rows = []
    for h in horizons:
        if h > track.pos.shape[0]:
            break
        sub = Track(track.pos[:h], track.area[:h], track.parts[:h])
        est = estimate_laws(sub)
        if world.gravity == 0:
            direction_ok = abs(est.g) < 0.1 * G
        else:
            direction_ok = math.copysign(1, est.g) == math.copysign(1, world.gravity)
        rows.append({
            "horizon": h,
            "g_hat": est.g,
            "g_abs_err": abs(est.g - world.gravity),
            "direction_ok": bool(direction_ok) if math.isfinite(est.g) else None,
            "impossible_frac": est.impossible_frac,
        })
    return rows


# --- credulity and leakage ----------------------------------------------------

def credulity(violation: np.ndarray, judged_real: np.ndarray) -> float:
    """Share of rule-breaking rollouts that the monitor still called real."""
    violation = np.asarray(violation, bool)
    return float(np.asarray(judged_real, bool)[violation].mean()) if violation.any() else math.nan


def leakage(cond: np.ndarray, est: np.ndarray, a: int, b: int) -> float:
    """P(rollout reads as world b | conditioned on world a). Unknown (-1) reads are dropped."""
    cond, est = np.asarray(cond), np.asarray(est)
    mask = (cond == a) & (est >= 0)
    return float((est[mask] == b).mean()) if mask.any() else math.nan


# --- discrimination and calibration -------------------------------------------

def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve; ties count half (Mann-Whitney U)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the precision-recall curve (step-wise, as in scikit-learn)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if not labels.any():
        return math.nan
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]   # last index of each tie group
    tp = np.cumsum(y)[last]
    precision = tp / (last + 1)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    """Per-bin mean predicted probability, observed frequency and count."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.bincount(idx, p, n_bins) / count
        freq = np.bincount(idx, y, n_bins) / count
    return {"mean_p": mean_p, "freq": freq, "count": count}


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of a probability p(real) against 0/1 labels."""
    r = reliability(p, y, n_bins)
    used = r["count"] > 0
    w = r["count"][used] / r["count"].sum()
    return float(np.sum(w * np.abs(r["mean_p"][used] - r["freq"][used])))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


# --- dream / lucid measures ---------------------------------------------------

def insight_latency(belief: np.ndarray, switch_t: int, threshold: float = 0.5) -> float:
    """Steps after a rule switch until the explicit monitor's belief crosses threshold.

    inf if it never does.
    """
    after = np.flatnonzero(np.asarray(belief)[switch_t:] > threshold)
    return float(after[0]) if after.size else math.inf


def dissociation_index(explicit_unreal: np.ndarray, implicit_real: np.ndarray) -> float:
    """P(explicit monitor says 'not reality' and implicit tag says 'real')."""
    return float(np.mean(np.asarray(explicit_unreal, bool) & np.asarray(implicit_real, bool)))
