"""Charts for profile_wan.py output: where the time goes, and GPU memory over the run.

    python scripts/profile/plot_profile.py --dir results/profile_mac

Writes <dir>/profile.png and prints the numbers behind it. Colors are the first slot of the
dataviz reference palette (one hue: every panel compares magnitudes, not identities).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BLUE, BLUE_LIGHT = "#257de0", "#cce3fd"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
KOREAN_FONTS = ["/System/Library/Fonts/Supplemental/AppleGothic.ttf"]


def use_korean_font() -> None:
    for path in KOREAN_FONTS:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def style(ax, title: str, grid_axis: str) -> None:
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9.5, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fmt_time(seconds: float) -> str:
    return f"{seconds / 60:.1f}분" if seconds >= 90 else f"{seconds:.0f}초" if seconds >= 10 else f"{seconds:.1f}초"


def ranked_bars(ax, rows: list[tuple[str, float]], total: float, title: str) -> None:
    rows = sorted(rows, key=lambda r: r[1])
    names, values = [r[0] for r in rows], [r[1] for r in rows]
    ax.barh(names, values, height=0.55, color=BLUE)
    for y, v in enumerate(values):
        ax.text(v + max(values) * 0.015, y, f"{fmt_time(v)}  ({v / total:.0%})", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, max(values) * 1.3)
    ax.set_xlabel("시간 (초)", color=INK2, fontsize=9.5)
    style(ax, title, "x")
    ax.tick_params(axis="y", labelsize=10.5, colors=INK)


def summarize(text: dict, video: dict) -> dict:
    st = {s["name"]: s["seconds"] for s in text["stages"] + video["stages"]}
    calls, n = video["calls"], video["n_blocks"]
    part = lambda p: sum(sum(calls[f"block{i}.{p}"]) for i in range(n))  # noqa: E731
    per_block = [sum(calls[f"block{i}"]) for i in range(n)]
    forward, blocks = sum(calls["forward"]), sum(per_block)
    attn1, attn2, ffn = part("attn1"), part("attn2"), part("ffn")
    ends = video["step_ends"]
    return {"stages": st, "total": sum(st.values()), "denoise": st["denoise"], "forward": forward,
            "attn1": attn1, "attn2": attn2, "ffn": ffn, "block_other": blocks - attn1 - attn2 - ffn,
            "outside_blocks": st["denoise"] - blocks, "per_block": per_block,
            "per_step": [b - a for a, b in zip(ends[:-1], ends[1:])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/profile_mac")
    args = ap.parse_args()
    d = Path(args.dir)
    text = json.loads((d / "profile_text.json").read_text())
    video = json.loads((d / "profile_video.json").read_text())
    s = summarize(text, video)
    cfg, st = video["config"], s["stages"]
    use_korean_font()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(f"Wan 2.1 T2V 1.3B 영상 1개 생성: 시간과 메모리가 쓰이는 곳", x=0.012, ha="left", fontsize=15,
                 color=INK)
    fig.text(0.012, 0.93, f"{cfg['width']}×{cfg['height']}, {cfg['num_frames']}프레임, {cfg['steps']}단계, "
             f"CFG {cfg['guidance']:g} · 장치: {video['device']} (글 인코더는 CPU) · 토큰 {video['tokens']:,}개 · "
             f"측정 1회", fontsize=10, color=INK2)

    ranked_bars(axes[0, 0], [("글 인코더 불러오기 (CPU)", st["t5_load"]), ("글 인코딩 (CPU)", st["t5_encode"]),
                             ("생성 모델·VAE 불러오기", st["load"]), (f"디노이징 {cfg['steps']}단계", st["denoise"]),
                             ("VAE 디코딩", st["decode"]), ("파일 저장", st["save"])],
                s["total"], f"① 단계별 시간 (전체 {fmt_time(s['total'])})")

    ranked_bars(axes[0, 1], [("셀프 어텐션", s["attn1"]), ("피드포워드", s["ffn"]), ("크로스 어텐션", s["attn2"]),
                             ("블록 안 기타 (정규화, 형 변환)", s["block_other"]),
                             ("블록 밖 (임베딩, 출력층, 스케줄러)", s["outside_blocks"])],
                s["denoise"], f"② 디노이징 안에서 (디노이징 {fmt_time(s['denoise'])})")

    ax = axes[1, 0]
    n = video["n_blocks"]
    ax.bar(range(1, n + 1), s["per_block"], width=0.7, color=BLUE)
    ax.set_xlim(0.2, n + 0.8)
    ax.set_ylim(0, max(s["per_block"]) * 1.15)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("블록 번호", color=INK2, fontsize=9.5)
    ax.set_ylabel(f"{cfg['steps']}단계 합계 (초)", color=INK2, fontsize=9.5)
    style(ax, f"③ 블록 {n}개 각각의 시간", "y")

    ax = axes[1, 1]
    mem = video["memory"]
    t = [x / 60 for x in mem["t"]]
    gpu = [x / 2**30 for x in mem["gpu"]]
    ax.fill_between(t, gpu, color=BLUE_LIGHT, linewidth=0)
    ax.plot(t, gpu, color=BLUE, linewidth=2)
    top = max(gpu) * 1.22
    labels = {"load": "불러오기", "denoise": "디노이징", "decode": "디코딩", "save": "저장"}
    for stage in video["stages"]:
        ax.axvline(stage["start"] / 60, color=AXIS, linewidth=0.8)
        if stage["name"] == "denoise":
            ax.text((stage["start"] + stage["end"]) / 120, top * 0.955, labels["denoise"], ha="center",
                    fontsize=9.5, color=INK2)
        if stage["name"] == "decode":  # a narrow band at the right edge: keep the label inside the axes
            ax.text(t[-1], top * 0.955, labels["decode"] + " ", ha="right", fontsize=9.5, color=INK2)
    peak = max(range(len(gpu)), key=gpu.__getitem__)
    ax.plot([t[peak]], [gpu[peak]], "o", color=BLUE, markersize=7, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"최대 {gpu[peak]:.1f}GB", (t[peak], gpu[peak]), xytext=(-10, -16), textcoords="offset points",
                ha="right", fontsize=10, color=INK)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, top)
    ax.set_xlabel("경과 시간 (분)", color=INK2, fontsize=9.5)
    ax.set_ylabel("GB", color=INK2, fontsize=9.5)
    style(ax, "④ GPU 메모리 (MPS가 잡은 양)", "y")

    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=2.2, w_pad=2.5)
    fig.savefig(d / "profile.png", facecolor="white")

    print(f"total {s['total']:.1f}s")
    for k, v in st.items():
        print(f"  {k:10s} {v:8.1f}s  {v / s['total']:.1%}")
    print(f"denoise {s['denoise']:.1f}s, of which transformer forward {s['forward']:.1f}s")
    for k in ("attn1", "ffn", "attn2", "block_other", "outside_blocks"):
        print(f"  {k:15s} {s[k]:8.1f}s  {s[k] / s['denoise']:.1%}")
    pb, ps = s["per_block"], s["per_step"]
    print(f"per block: min {min(pb):.2f}s max {max(pb):.2f}s | per step: min {min(ps):.2f}s max {max(ps):.2f}s")
    print(f"gpu peak {max(gpu):.2f}GB at {t[peak]:.2f} min | rss peak {max(mem['rss']) / 2**30:.2f}GB")
    for stage in video["stages"]:
        in_stage = [g for x, g in zip(mem["t"], gpu) if stage["start"] <= x <= stage["end"]]
        print(f"  gpu max during {stage['name']:8s} {max(in_stage, default=0):.2f}GB")


if __name__ == "__main__":
    main()
