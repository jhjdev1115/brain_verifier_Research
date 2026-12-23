"""Week 1-3 judgment experiments (plan section 5.1) and the G0 decision.

P1 seed spread: is the texture deficit systematic, or does it vary from seed to seed?
P2 VAE ceiling: how much of the gap does VAE compression alone explain?
P3 x0_hat per step: when does fine detail appear? This sets the early/mid/late windows.

All inputs are frame-averaged high-frequency energies (texloc.spectral.Spectrum.hf).
Thresholds are fixed here before any data is seen and must not be tuned afterwards.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    systematic_frac: float = 0.8   # P1: >= 80% of (prompt, seed) pairs below the VAE reference
    vae_share_both: float = 0.5    # P2: VAE explains >= 50% of the gap -> fix the VAE decoder too
    vae_share_only: float = 0.8    # P2: >= 80% -> the VAE decoder alone
    rise: tuple[float, float] = (1 / 3, 2 / 3)  # P3: x0_hat HF reaches 1/3 and 2/3 of the final value
    n_boot: int = 10_000
    seed: int = 0


def _boot_ci(per_prompt: np.ndarray, stat, th: Thresholds) -> tuple[float, float]:
    """95% percentile bootstrap over prompts. per_prompt: (n_prompts, ...) rows resampled together."""
    rng = np.random.default_rng(th.seed)
    n = len(per_prompt)
    vals = [stat(per_prompt[rng.integers(0, n, n)]) for _ in range(th.n_boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def judge_p1(gen_hf: dict[str, np.ndarray], ref_hf: dict[str, float], th: Thresholds = Thresholds()) -> dict:
    """Generated clips (several seeds per prompt) against the VAE-roundtripped real clip of the same scene.

    gap = ln(E_hf(generated) / E_hf(real after VAE)); below 0 means less fine detail than the VAE allows.
    """
    ids = sorted(gen_hf)
    gaps = [np.log(np.asarray(gen_hf[i], dtype=float)) - math.log(ref_hf[i]) for i in ids]
    per_prompt_mean = np.array([g.mean() for g in gaps])
    all_gaps = np.concatenate(gaps)
    mean_gap = float(per_prompt_mean.mean())
    seed_sd = float(np.mean([g.std(ddof=1) for g in gaps]))
    out = {
        "n_prompts": len(ids),
        "n_clips": int(all_gaps.size),
        "frac_below": float((all_gaps < 0).mean()),
        "mean_gap": mean_gap,
        "mean_gap_ci": _boot_ci(per_prompt_mean, np.mean, th),
        "seed_sd": seed_sd,
        "prompt_sd": float(per_prompt_mean.std(ddof=1)),
        "best_seed_reaches_ref": float(np.mean([g.max() >= 0 for g in gaps])),
        "per_prompt_gap": dict(zip(ids, per_prompt_mean.round(4).tolist())),
    }
    if out["frac_below"] >= th.systematic_frac and out["mean_gap_ci"][1] < 0:
        verdict = "systematic"
    elif seed_sd > abs(mean_gap):
        verdict = "seed_variation"
    elif out["mean_gap_ci"][0] >= 0:
        verdict = "no_deficit"
    else:
        verdict = "unclear"
    out["verdict"] = verdict
    return out


def judge_p2(real_hf: dict[str, float], vae_hf: dict[str, float], gen_hf: dict[str, np.ndarray],
             th: Thresholds = Thresholds()) -> dict:
    """Share of the real-vs-generated HF gap that the VAE roundtrip alone already loses.

    vae_loss = ln(E_real / E_vae), total_gap = ln(E_real) - mean over seeds of ln(E_gen),
    share = mean(vae_loss) / mean(total_gap) across prompts.
    """
    ids = sorted(gen_hf)
    rows = np.array([[math.log(real_hf[i] / vae_hf[i]),
                      math.log(real_hf[i]) - np.log(np.asarray(gen_hf[i], dtype=float)).mean()] for i in ids])

    def share(r: np.ndarray) -> float:
        total = r[:, 1].mean()
        return r[:, 0].mean() / total if total > 0 else math.nan

    s = share(rows)
    out = {
        "n_prompts": len(ids),
        "mean_vae_loss": float(rows[:, 0].mean()),
        "mean_total_gap": float(rows[:, 1].mean()),
        "vae_share": float(s),
        "vae_share_ci": _boot_ci(rows, share, th),
    }
    if math.isnan(s):
        target = "none"
    elif s >= th.vae_share_only:
        target = "vae"
    elif s >= th.vae_share_both:
        target = "both"
    else:
        target = "dit"
    out["target"] = target
    return out


def judge_p3(curves: list[dict], th: Thresholds = Thresholds()) -> dict:
    """curves: one dict per generated clip with keys
    steps (captured step indices), timesteps (t at those steps), hf (E_hf of decoded x0_hat), final_hf.
    All clips must share the same captured steps. Returns the step and t boundaries of the 3 windows.
    """
    steps = np.asarray(curves[0]["steps"])
    ts = np.asarray(curves[0]["timesteps"], dtype=float)
    for c in curves:
        if not np.array_equal(np.asarray(c["steps"]), steps):
            raise ValueError("all clips must be captured at the same steps")
    h = np.array([np.asarray(c["hf"], dtype=float) / c["final_hf"] for c in curves])
    mean_h = h.mean(axis=0)
    bounds = []
    for level in th.rise:
        hit = np.nonzero(mean_h >= level)[0]
        bounds.append(int(hit[0]) if hit.size else len(steps) - 1)
    (k1, k2) = bounds
    if k2 <= k1:  # a jump past both levels at once: keep the middle window one capture wide
        k2 = min(k1 + 1, len(steps) - 1)

    def t_between(k: int) -> float:  # halfway between the captured step and the one before it
        return float((ts[k - 1] + ts[k]) / 2) if k > 0 else float(ts[0]) + 1.0  # k = 0: earlier window empty

    t1, t2 = t_between(k1), t_between(k2)
    return {
        "steps": steps.tolist(),
        "timesteps": ts.round(2).tolist(),
        "mean_rel_hf": mean_h.round(4).tolist(),
        "boundary_steps": [int(steps[k1]), int(steps[k2])],
        "boundary_t": [round(t1, 2), round(t2, 2)],
        # windows for GridIntervention.add(t_lo=..., t_hi=...): t_lo <= t < t_hi
        "windows": {"early": [t1, 1001.0], "mid": [t2, t1], "late": [0.0, t2]},
    }


def g0_decision(p1: dict, p2: dict, p3: dict) -> dict:
    """What to fix (plan gate G0, week 3) and over which denoising windows."""
    if p1["verdict"] == "seed_variation":
        target, note = "none", "시드마다 크게 흩어진다. 다시 뽑기로 충분할 수 있으므로 방향을 다시 정한다."
    elif p1["verdict"] == "no_deficit":
        target, note = "none", "생성 영상의 고주파가 VAE 기준보다 낮지 않다. 고칠 결함이 없으므로 방향을 다시 정한다."
    else:
        target = p2["target"]
        note = {"dit": "DiT 블록을 고친다.", "both": "DiT 블록과 VAE 디코더를 함께 후보로 둔다.",
                "vae": "VAE 디코더를 고친다.", "none": "P2에서 차이가 없어 대상을 정할 수 없다."}[target]
        if p1["verdict"] == "unclear":
            note += " 다만 P1 판정이 분명하지 않으므로 표본을 늘려 다시 본다."
    return {"target": target, "note": note, "windows": p3["windows"]}


def report_markdown(p1: dict, p2: dict, p3: dict, g0: dict, th: Thresholds, cutoff: float) -> str:
    f = lambda x: f"{x:.3f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    lines = [
        "# G0 판가름 실험 결과",
        "",
        f"고주파 경계 {cutoff} cycles/pixel. 판정 기준(실험 전 고정): P1 체계적 편향 {th.systematic_frac:.0%} 이상, "
        f"P2 VAE 몫 {th.vae_share_both:.0%} 이상이면 둘 다, {th.vae_share_only:.0%} 이상이면 VAE만, "
        f"P3 구간 경계 {th.rise[0]:.2f}·{th.rise[1]:.2f}, 부트스트랩 {th.n_boot}회.",
        "",
        f"## 결론: 고칠 대상 `{g0['target']}`",
        "",
        g0["note"],
        "",
        "| 구간 | t 범위 (t_lo <= t < t_hi) |",
        "| --- | --- |",
        *[f"| {k} | {f(v[0])} ~ {f(v[1])} |" for k, v in g0["windows"].items()],
        "",
        f"## P1 시드 편차: `{p1['verdict']}`",
        "",
        "| 항목 | 값 |",
        "| --- | --- |",
        f"| 프롬프트 / 영상 수 | {p1['n_prompts']} / {p1['n_clips']} |",
        f"| VAE 기준보다 고주파가 낮은 영상 비율 | {f(p1['frac_below'])} |",
        f"| 평균 차이 ln(E_gen / E_vae) | {f(p1['mean_gap'])} {ci(p1['mean_gap_ci'])} |",
        f"| 시드 간 표준편차 (프롬프트 평균) | {f(p1['seed_sd'])} |",
        f"| 프롬프트 간 표준편차 | {f(p1['prompt_sd'])} |",
        f"| 가장 좋은 시드가 기준에 닿은 프롬프트 비율 | {f(p1['best_seed_reaches_ref'])} |",
        "",
        f"## P2 VAE 상한: `{p2['target']}`",
        "",
        "| 항목 | 값 |",
        "| --- | --- |",
        f"| VAE 손실 ln(E_real / E_vae) | {f(p2['mean_vae_loss'])} |",
        f"| 전체 차이 ln(E_real / E_gen) | {f(p2['mean_total_gap'])} |",
        f"| VAE가 설명하는 몫 | {f(p2['vae_share'])} {ci(p2['vae_share_ci'])} |",
        "",
        "## P3 단계별 x̂₀",
        "",
        f"x̂₀의 고주파가 최종값의 {th.rise[0]:.2f}, {th.rise[1]:.2f}에 이르는 단계: "
        f"{p3['boundary_steps']} (t = {p3['boundary_t']})",
        "",
        "| 단계 | t | 최종 대비 고주파 |",
        "| --- | --- | --- |",
        *[f"| {s} | {t} | {h} |" for s, t, h in zip(p3["steps"], p3["timesteps"], p3["mean_rel_hf"])],
        "",
    ]
    return "\n".join(lines)
