import math

import numpy as np
import pytest

from texloc.judge import Thresholds, g0_decision, judge_p1, judge_p2, judge_p3, report_markdown

TH = Thresholds(n_boot=2000)
IDS = [f"c{i:02d}" for i in range(20)]


def gen_from(ref, mean, sd, seed=0, n_seeds=10):
    rng = np.random.default_rng(seed)
    return {i: ref[i] * np.exp(mean + sd * rng.standard_normal(n_seeds)) for i in IDS}


@pytest.fixture
def ref():
    rng = np.random.default_rng(42)
    return {i: float(np.exp(rng.normal(-6, 0.5))) for i in IDS}


def test_p1_verdicts(ref):
    assert judge_p1(gen_from(ref, -0.5, 0.1), ref, TH)["verdict"] == "systematic"
    assert judge_p1(gen_from(ref, -0.1, 1.0), ref, TH)["verdict"] == "seed_variation"
    assert judge_p1(gen_from(ref, 0.3, 0.05), ref, TH)["verdict"] == "no_deficit"
    p1 = judge_p1(gen_from(ref, -0.5, 0.1), ref, TH)
    assert p1["mean_gap"] == pytest.approx(-0.5, abs=0.05)
    assert p1["mean_gap_ci"][0] < p1["mean_gap"] < p1["mean_gap_ci"][1]


@pytest.mark.parametrize("vae_loss, gen_gap, target", [(0.6, 0.7, "vae"), (0.4, 0.7, "both"), (0.1, 1.0, "dit")])
def test_p2_share_picks_the_target(vae_loss, gen_gap, target):
    real = {i: 1.0 for i in IDS}
    vae = {i: math.exp(-vae_loss) for i in IDS}
    gen = {i: np.full(10, math.exp(-gen_gap)) for i in IDS}
    p2 = judge_p2(real, vae, gen, TH)
    assert p2["vae_share"] == pytest.approx(vae_loss / gen_gap)
    assert p2["target"] == target


def test_p3_boundaries_follow_the_rise_of_fine_detail():
    steps = np.r_[np.arange(0, 50, 5), 49]
    ts = np.linspace(999, 20, 50)[steps]
    curves = [{"steps": steps, "timesteps": ts, "hf": 2.0 / (1 + np.exp(-(steps - 25 - d) / 3.0)), "final_hf": 2.0}
              for d in (-2, 0, 2)]
    p3 = judge_p3(curves, TH)
    s1, s2 = p3["boundary_steps"]
    assert s1 < s2 and 20 <= s1 <= 25 and 25 <= s2 <= 30
    w = p3["windows"]
    assert w["late"][0] == 0 and w["late"][1] == w["mid"][0] < w["mid"][1] == w["early"][0] < w["early"][1]
    with pytest.raises(ValueError):
        judge_p3(curves + [{**curves[0], "steps": steps + 1}], TH)


def test_p3_detail_present_from_the_first_step_leaves_the_early_window_empty():
    steps = np.r_[np.arange(0, 50, 5), 49]
    ts = np.linspace(999, 20, 50)[steps]
    p3 = judge_p3([{"steps": steps, "timesteps": ts, "hf": np.ones(len(steps)), "final_hf": 1.0}], TH)
    assert p3["boundary_steps"] == [0, 5]
    assert p3["windows"]["early"][0] > ts[0]  # no timestep falls in the early window


def test_g0_and_report(ref):
    p1 = judge_p1(gen_from(ref, -0.5, 0.1), ref, TH)
    p2 = judge_p2({i: 1.0 for i in IDS}, {i: math.exp(-0.1) for i in IDS}, {i: np.full(10, math.exp(-1.0)) for i in IDS}, TH)
    steps = np.r_[np.arange(0, 50, 5), 49]
    p3 = judge_p3([{"steps": steps, "timesteps": np.linspace(999, 20, 50)[steps],
                    "hf": np.linspace(0.01, 1, len(steps)), "final_hf": 1.0}], TH)
    g0 = g0_decision(p1, p2, p3)
    assert g0["target"] == "dit"
    assert g0_decision({**p1, "verdict": "seed_variation"}, p2, p3)["target"] == "none"
    md = report_markdown(p1, p2, p3, g0, TH, 0.125)
    assert "## P1" in md and "`dit`" in md
