import math

import numpy as np

from dreamwm.metrics import (auroc, average_precision, brier, credulity, dissociation_index, ece,
                             insight_latency, leakage)


def test_auroc_known_values():
    y = np.array([0, 0, 1, 1])
    assert auroc([0.1, 0.2, 0.8, 0.9], y) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], y) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], y) == 0.5
    assert auroc([0.1, 0.4, 0.35, 0.8], y) == 0.75
    assert math.isnan(auroc([0.1, 0.2], [1, 1]))


def test_average_precision_matches_hand_computation():
    # Ranked: 0.9 (pos), 0.8 (neg), 0.7 (pos) -> AP = 0.5*1 + 0.5*(2/3)
    assert math.isclose(average_precision([0.9, 0.8, 0.7], [1, 0, 1]), 0.5 + 1 / 3)
    assert average_precision([0.9, 0.1], [1, 0]) == 1.0


def test_ece_and_brier():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = rng.uniform(size=p.size) < p                  # perfectly calibrated
    assert ece(p, y) < 0.01
    assert ece(np.full(1000, 0.9), np.zeros(1000)) > 0.89
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == 0.25


def test_credulity_and_leakage():
    assert credulity([1, 1, 0, 1], [1, 0, 1, 1]) == 2 / 3
    assert math.isnan(credulity([0, 0], [1, 1]))
    cond = np.array([0, 0, 0, 0, 1, 1])
    est = np.array([0, 1, -1, 0, 1, 0])
    assert leakage(cond, est, 0, 1) == 1 / 3          # the unknown (-1) read is dropped
    assert leakage(cond, est, 1, 0) == 0.5


def test_insight_latency_and_dissociation():
    belief = np.array([0.1, 0.1, 0.2, 0.4, 0.7, 0.9])
    assert insight_latency(belief, 2) == 2.0
    assert insight_latency(belief, 2, threshold=0.95) == math.inf
    assert dissociation_index([1, 1, 0, 0], [1, 0, 1, 0]) == 0.25
