"""Figures for the study book -> fig/*.svg. Every plotted number is computed here or cited in the caption.
python figures.py <train_tiny out.npz> <texsyn out.npz> <hf_check out.npz>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager

import examples as ex
import materials
import tiny

KO = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
font_manager.fontManager.addfont(KO)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=KO).get_name(), "axes.unicode_minus": False,
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "svg.fonttype": "path", "legend.frameon": False})
OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
W = 6.0  # inches; text width of the book


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.03, facecolor="white", dpi=200)
    plt.close(fig)


def img(ax, a, title=None, v=1.0, size=9):
    ax.imshow(a, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=size, color=INK, pad=4)


def plain_log(ax):
    ax.set_yscale("log"); ax.minorticks_off()
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.10g}"))


def rowlabel(ax, s):
    ax.text(-0.08, 0.5, s, transform=ax.transAxes, ha="right", va="center", fontsize=9, color=INK)


def fig_fit():
    x, y, log, snap = ex.ex_first_network()
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25], wspace=0.28))
    for a, (k, title) in zip(axs, [(0, "학습 전"), (50, "50번 고친 뒤"), (1000, "1,000번 고친 뒤")]):
        a.plot(x[:, 0], y[:, 0], ".", ms=2.5, color="#b5b5b5")
        a.plot(x[:, 0], snap[k][:, 0], color=BLUE)
        a.set_title(title, fontsize=9, color=INK); a.set_ylim(-1.5, 1.5); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axs[3].plot(range(1, 1001), log, color=BLUE, lw=1.6); plain_log(axs[3])
    axs[3].set_title("손실(틀린 정도)", fontsize=9, color=INK); axs[3].set_xlabel("고친 횟수", fontsize=8)
    axs[3].tick_params(labelsize=7.5)
    save(fig, "fit"); print("fit loss", log[0], log[-1])


def fig_conv():
    a = torch.from_numpy(materials.sample(0, np.random.default_rng(3)))[None, None]
    ks = [("세로선을 찾는 필터", [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), ("가로선을 찾는 필터", [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
          ("흐리게 하는 필터", [[1, 1, 1], [1, 1, 1], [1, 1, 1]])]
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.85), gridspec_kw=dict(wspace=0.1))
    img(axs[0], a[0, 0], "입력 (천)")
    for ax, (name, k) in zip(axs[1:], ks):
        k = torch.tensor(k, dtype=torch.float32)
        k = k / k.abs().sum()
        o = F.conv2d(a, k[None, None])[0, 0]
        img(ax, o, name, v=float(o.abs().max()))
    save(fig, "conv")


def fig_materials():
    r = np.random.default_rng(1)
    fig, axs = plt.subplots(4, 6, figsize=(W, 4.05), gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for k in range(4):
        for j in range(6): img(axs[k, j], materials.sample(k, r))
        rowlabel(axs[k, 0], materials.NAMES[k])
    save(fig, "materials")


def fig_forward():
    r = np.random.default_rng(8); g = torch.Generator().manual_seed(0)
    ts = [0, 50, 150, 300, 500, 999]
    fig = plt.figure(figsize=(W, 3.15)); gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.95], wspace=0.06, hspace=0.06)
    for row, k in enumerate((2, 0)):
        x0 = torch.from_numpy(materials.sample(k, r))[None, None]; eps = torch.randn(x0.shape, generator=g)
        for j, t in enumerate(ts):
            ax = fig.add_subplot(gs[row, j]); xt = x0 if t == 0 else tiny.add_noise(x0, torch.tensor([t]), eps)
            img(ax, xt[0, 0], ("원본" if t == 0 else f"t = {t}") if row == 0 else None, v=1.6)
            if j == 0: rowlabel(ax, materials.NAMES[k])
    ax = fig.add_subplot(gs[2, :]); p = ax.get_position(); ax.set_position([p.x0 + 0.03, p.y0 - 0.10, p.width - 0.03, p.height * 0.92])
    ax.plot(tiny.abar.sqrt(), color=BLUE); ax.plot((1 - tiny.abar).sqrt(), color=ORANGE)
    ax.text(610, 0.25, "원본에 곱하는 값", fontsize=8.5, color=INK); ax.text(610, 0.74, "노이즈에 곱하는 값", fontsize=8.5, color=INK)
    ax.set_xlabel("시점 t (클수록 노이즈가 많다)", fontsize=8.5); ax.set_xlim(0, 999); ax.set_ylim(0, 1.05); ax.tick_params(labelsize=8)
    save(fig, "forward")


def fig_spectrum():
    r = np.random.default_rng(4); a = materials.sample(2, r).astype(float); s = ex.scramble_phase(a, r)
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95), gridspec_kw=dict(width_ratios=[1, 1, 1.5], wspace=0.14))
    img(axs[0], a - a.mean(), "원본 무늬"); img(axs[1], s - s.mean(), "위상만 섞은 무늬")
    f = (np.arange(32) + 0.5) / 64
    ax = axs[2]; p = ax.get_position(); ax.set_position([p.x0 + 0.045, p.y0 + 0.03, p.width - 0.045, p.height - 0.03])
    ax.plot(f, ex.power_by_frequency(a), color=BLUE, label="원본"); ax.plot(f, ex.power_by_frequency(s), color=ORANGE, label="위상 섞음")
    plain_log(ax); ax.set_xlabel("촘촘함 (주파수, 1픽셀당 반복 수)", fontsize=8); ax.set_title("촘촘함별 에너지", fontsize=9, color=INK)
    ax.tick_params(labelsize=7.5); ax.legend(fontsize=8, loc="upper right")
    save(fig, "spectrum")


def fig_synthesis(path):
    d = np.load(path)
    fig, axs = plt.subplots(3, 4, figsize=(W * 0.82, 3.75), gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for k in range(4):
        for i, (n, lab) in enumerate((("t", "예시"), ("s", "출발점 (노이즈)"), ("o", "통계만 맞춘 결과"))):
            img(axs[i, k], d[f"{n}{k}"], materials.NAMES[k] if i == 0 else None)
            if k == 0: rowlabel(axs[i, 0], lab)
    save(fig, "synthesis")


def fig_pc():
    rng = np.random.default_rng(0); n = 24
    cut = lambda k: materials.sample(k, rng)[:n, :n].ravel().astype(float)

    def learn(k):
        tr = np.stack([cut(k) for _ in range(3000)]); mean = tr.mean(0)
        return mean, np.linalg.svd(tr - mean, full_matrices=False)[2][:60].T

    (mf, Uf), (mw, Uw) = learn(0), learn(1)
    clean = cut(0); noisy = clean + 0.5 * rng.standard_normal(n * n)
    _, e, p = ex.predictive_coding(noisy - mf, Uf); p = p + mf
    _, _, w = ex.predictive_coding(noisy - mw, Uw); w = w + mw
    fig = plt.figure(figsize=(W, 2.75)); gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95], wspace=0.07, hspace=0.3)
    shown = [(noisy, "입력"), (p[1], "1번 고침"), (p[8], "8번 고침"), (p[-1], "59번 고침"), (clean, "정답"), (w[-1], "나무 지식으로")]
    for j, (a, t) in enumerate(shown): img(fig.add_subplot(gs[0, j]), a.reshape(n, n), t, size=8.5)
    d = ((p - clean) ** 2).mean(1)
    ax = fig.add_subplot(gs[1, :5]); q = ax.get_position(); ax.set_position([q.x0 + 0.035, q.y0, q.width - 0.035, q.height])
    ax.plot(e, color=ORANGE); ax.plot(d, color=BLUE)
    ax.text(59.8, e[-1], "입력과의 차이\n(예측 오차)", fontsize=8.5, color=INK, va="center"); ax.text(59.8, d[-1], "정답과의 차이", fontsize=8.5, color=INK, va="center")
    ax.set_xlim(0, 59); ax.set_ylim(0, None); ax.set_xlabel("고친 횟수", fontsize=8.5); ax.tick_params(labelsize=8)
    save(fig, "pc"); print("pc: err", e[0], e[-1], "to clean", d[0], d[-1], "wrong", ((w[-1] - clean) ** 2).mean(), "input", ((noisy - clean) ** 2).mean())


def fig_shift():
    """Pixel error vs texture statistics for the same fabric moved by 4 px."""
    s0 = materials.S; materials.S = 96; materials.YY, materials.XX = np.mgrid[0:96, 0:96].astype(float)
    a = materials.fabric(np.random.default_rng(3)) / 2.5; wd = (materials.wood(np.random.default_rng(3)) / 2.5)[:64, :64]
    materials.S = s0; materials.YY, materials.XX = np.mgrid[0:s0, 0:s0].astype(float)
    x = a[:64, :64]; torch.manual_seed(0); f = torch.randn(64, 1, 7, 7); f = f - f.mean((2, 3), keepdim=True); f = f / f.flatten(1).norm(dim=1)[:, None, None, None]
    G = lambda im: ex.gram(F.relu(F.conv2d(torch.tensor(im, dtype=torch.float32)[None, None], f))[0])
    gd = lambda q: (((G(x) - G(q)) ** 2).mean() / (G(x) ** 2).mean()).item()
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.0), gridspec_kw=dict(wspace=0.12))
    for ax, (im, t) in zip(axs, [(x, "기준 천"), (a[:64, 4:68], "4픽셀 옮긴 천"), (wd, "나무"), (np.full((64, 64), x.mean()), "회색 한 장")]):
        img(ax, im, t); m, g = ((x - im) ** 2).mean(), gd(im); print("shift", t, m, g)
        ax.text(0.5, -0.07, f"픽셀 차이 {m:.2f}\n통계 차이 {g:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK, linespacing=1.5)
    save(fig, "shift")


def fig_seeds():
    x = torch.linspace(-3, 3, 400)[:, None]; res = []
    for s in range(20):
        torch.manual_seed(100 + s); xx = torch.rand(60, 1) * 6 - 3; yy = torch.sin(2 * xx) + 0.1 * torch.randn_like(xx)
        net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(500):
            l = ((net(xx) - yy) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): res.append(((net(x) - torch.sin(2 * x)) ** 2).mean().item())
    r = np.array(res) * 1000; print("seeds x1e-3: min", r.min(), "median", np.median(r), "max", r.max())
    fig, ax = plt.subplots(figsize=(W, 1.25)); rng = np.random.default_rng(0)
    ax.scatter(r, rng.uniform(-0.25, 0.25, 20), s=42, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axvline(np.median(r), color=INK2, lw=1.5, ls=(0, (6, 4))); ax.text(np.median(r), 0.62, f" 중앙값 {np.median(r):.1f}", fontsize=8.5, color=INK)
    ax.set_ylim(-0.6, 0.9); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False); ax.set_xlim(0, None)
    ax.set_xlabel("정답과의 차이 (×0.001, 작을수록 좋다)", fontsize=8.5); ax.tick_params(labelsize=8); save(fig, "seeds")


def fig_trig():
    rows = [("실제 사진 (기준)", 0.105), ("VAR-d30", 0.438), ("SiT-XL/2", 0.476), ("DiT-XL/2", 0.490), ("PixelMeanFlow", 0.667),
            ("LlamaGen-3B", 0.954), ("RAR-XXL", 0.981), ("BigGAN-deep", 1.175), ("StyleGAN-XL", 1.194), ("ADM-G", 1.329)]
    fig, ax = plt.subplots(figsize=(W, 2.75)); y = np.arange(len(rows))[::-1]
    ax.barh(y, [v for _, v in rows], height=0.62, color=["#9a9a9a"] + [BLUE] * (len(rows) - 1))
    for yy, (_, v) in zip(y, rows): ax.text(v + 0.015, yy, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [n for n, _ in rows], fontsize=8.5, color=INK); ax.set_xlim(0, 1.45); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("실제 사진 질감과의 거리 (TRIG, 작을수록 가깝다)", fontsize=8.5); save(fig, "trig")


def fig_tiny(path):
    d = np.load(path); pick = [1, 6, 11, 16]
    cols = [(d["snap100"], "100번"), (d["snap500"], "500번"), (d["snap2000"], "2,000번"), (d["final"], f"{len(d['losses']):,}번")]
    r = np.random.default_rng(77)
    fig, axs = plt.subplots(4, 5, figsize=(W * 0.88, 4.35), gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for k in range(4):
        for j, (a, t) in enumerate(cols): img(axs[k, j], a[pick[k], 0], t if k == 0 else None)
        img(axs[k, 4], materials.sample(k, r), "학습 재료" if k == 0 else None); rowlabel(axs[k, 0], materials.NAMES[k])
    save(fig, "tiny_progress")
    sel = range(len(d["kept_t"])); fig, axs = plt.subplots(2, len(sel), figsize=(W, 1.75), gridspec_kw=dict(wspace=0.06, hspace=0.06))
    for j in sel:
        img(axs[0, j], d["kept_xt"][j, 11, 0], f"t = {d['kept_t'][j]}", v=1.6, size=8); img(axs[1, j], d["kept_x0"][j, 11, 0])
    rowlabel(axs[0, 0], "지금 그림"); rowlabel(axs[1, 0], "예상 완성본"); save(fig, "tiny_sampling")
    l = d["losses"]; k = 50; sm = np.convolve(l, np.ones(k) / k, "valid")
    fig, ax = plt.subplots(figsize=(W, 1.7)); ax.plot(np.arange(k, len(l) + 1), sm, color=BLUE, lw=1.6); plain_log(ax); ax.set_yticks([0.05, 0.1, 0.2, 0.4])
    ax.set_xlabel("고친 횟수", fontsize=8.5); ax.set_title("노이즈를 맞히는 손실 (50번 평균)", fontsize=9, color=INK, loc="left"); ax.tick_params(labelsize=8); save(fig, "tiny_loss")
    # metric pitfall quoted in ch. 12: spectrum distance of the 500-step and final models, 5 images each
    r = np.random.default_rng(99); f = (np.arange(32) + 0.5) / 64
    spec = lambda a: np.stack([ex.power_by_frequency(i) for i in a.astype(float)]).mean(0)
    dist = lambda a, b: float(np.abs(np.log10(spec(a)[1:]) - np.log10(spec(b)[1:])).mean())
    for k in range(4):
        real = np.stack([materials.sample(k, r) for _ in range(40)])
        print(" spectrum distance", materials.NAMES[k], "500:", round(dist(d["snap500"][k * 5:k * 5 + 5, 0], real), 3), "final:", round(dist(d["final"][k * 5:k * 5 + 5, 0], real), 3))
    print("tiny: params", d["n_params"], "sec", d["seconds"], "loss last100", l[-100:].mean(), "first", l[0])


def fig_detail(path):
    d = np.load(path); f = (np.arange(32) + 0.5) / 64
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.8), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.14))
    smooth = lambda v: np.convolve(v, np.ones(3) / 3, "valid")
    for k, ax in enumerate(axs):
        for key, c, n in (("gen50", ORANGE, "50번 되풀이"), ("gen1000", BLUE, "1,000번 되풀이")):
            ax.plot(smooth(f), smooth(d[key][k].mean(0)) / smooth(d["real"][k].mean(0)), color=c, label=n, lw=1.8)
        ax.axhline(1, color=INK2, lw=1.2, ls=(0, (6, 4))); ax.set_ylim(0, 1.6); ax.set_xlim(0.1, 0.5); ax.set_xticks([0.2, 0.4])
        ax.set_title(materials.NAMES[k], fontsize=9, color=INK); ax.tick_params(labelsize=7.5)
    axs[0].text(0.12, 1.07, "재료와 같음", fontsize=8, color=INK2); axs[0].set_ylabel("재료 대비 에너지", fontsize=8.5)
    fig.supxlabel("촘촘함 (주파수)", fontsize=8.5, color=INK2, y=-0.09); h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.2)); save(fig, "tiny_spectrum")
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), gridspec_kw=dict(wspace=0.05))
    img(axs[0], materials.sample(3, np.random.default_rng(12)), "학습 재료")
    for ax, s in zip(axs[1:], (50, 250, 1000)): img(ax, d[f"img{s}"][3, 0], f"{s:,}번")
    save(fig, "tiny_detail")


def fig_cover(path):
    """Rows: 6 generated images. Columns: the sampling path from noise to texture."""
    from PIL import Image
    d = np.load(path); rows = [10, 1, 16, 5, 12, 3]
    cols = [d["kept_xt"][j] for j in (0, 2, 3, 4, 5, 6)] + [d["final"]]
    g = np.concatenate([np.concatenate([np.clip(c[k, 0] / (1.5 if j < len(cols) - 2 else 1.1), -1, 1) for j, c in enumerate(cols)], 1) for k in rows])
    u = ((g + 1) / 2)[..., None]; rgb = np.array([13, 35, 64]) * (1 - u) + np.array([236, 243, 252]) * u
    Image.fromarray(rgb.astype("uint8")).resize((g.shape[1] * 3, g.shape[0] * 3), 0).save(OUT / "cover.png")


if __name__ == "__main__":
    fig_fit(); fig_conv(); fig_materials(); fig_forward(); fig_spectrum(); fig_synthesis(sys.argv[2]); fig_pc(); fig_shift(); fig_seeds(); fig_trig()
    if Path(sys.argv[1]).exists(): fig_tiny(sys.argv[1]); fig_detail(sys.argv[3]); fig_cover(sys.argv[1])
