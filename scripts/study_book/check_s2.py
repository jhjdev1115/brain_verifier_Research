"""Follow-up to compare_ac.py: is C seed 2 really blurrier than A seed 2, and is the block's action the cause?

  python check_s2.py      needs results/ac_toy/{A,C}_s*.pt; prints the numbers and writes results/ac_toy/ac_s2.png (about 3 minutes)"""
from pathlib import Path

import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import compare_ac as ca, materials, tiny

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
out = Path(__file__).parents[2] / "results" / "ac_toy"
rng = np.random.default_rng(99)                      # same real images as compare_ac.main
real = np.stack([materials.sample(k, rng) for k in range(4) for _ in range(ca.N_REAL)]).reshape(4, ca.N_REAL, 64, 64).astype(float)
real_hi = [ca.fine_detail(real[k]) for k in range(4)]


def load(name, seed):
    m = tiny.TinyUNet(**ca.MODELS[name]).to(dev)
    m.load_state_dict(torch.load(out / f"{name}_s{seed}.pt", map_location=dev)); m.eval()
    return m


@torch.no_grad()
def gen(m, n=200, steps=50):
    lab = torch.arange(4, device=dev).repeat_interleave(n)
    g = torch.Generator().manual_seed(7)             # same starting noise as compare_ac.evaluate
    img = torch.cat([tiny.sample(m, lab[i:i + 200], steps=steps, generator=g) for i in range(0, len(lab), 200)])
    return img.cpu().numpy()[:, 0].reshape(4, n, 64, 64).astype(float)


def ratios(img): return [ca.fine_detail(img[k]) / real_hi[k] for k in range(4)]
fmt = lambda v: " ".join(f"{x:.3f}" for x in v)

a2, c2 = load("A", 2), load("C", 2)
ia, ic = gen(a2), gen(c2)
print("A s2        ", fmt(ratios(ia)))
print("C s2        ", fmt(ratios(ic)))
c2.fb1 = c2.fb2 = None
ioff = gen(c2)
print("C s2 부품 끔", fmt(ratios(ioff)))
print("C s2 켬/끔 그림 차이(상대 제곱 오차)", float(((ic - ioff) ** 2).mean() / (ic ** 2).mean()))

# inside the block: how good is the prediction, and how big is the correction it applies?
x, y = materials.dataset(1500, seed=0)
x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
g = torch.Generator().manual_seed(5)
i = torch.randperm(len(x), generator=g)[:64].to(dev)
t = torch.randint(0, tiny.T, (64,), generator=g).to(dev)
xt = tiny.add_noise(x[i], t, torch.randn(64, 1, 64, 64, generator=g).to(dev))
for s in (0, 1, 2):
    m = load("C", s); rec = {}
    for nm in ("fb1", "fb2"):
        getattr(m, nm).register_forward_hook(lambda mod, inp, o, nm=nm: rec.__setitem__(nm, (
            (mod.loss / inp[1].var()).item(), ((o - inp[1]).pow(2).mean() / inp[1].pow(2).mean()).item())))
    with torch.no_grad(): m(xt, t, y[i])
    print(f"C s{s}: " + "  ".join(f"{nm} 예측 오차/분산 {rec[nm][0]:.3f}, 고친 양/원래 크기 {rec[nm][1]:.5f}" for nm in rec))

plt.rcParams["font.family"] = "Apple SD Gothic Neo"  # shortcut: Mac font only, change it when this runs on the PC
cols = [("진짜", real), ("A 시드 2", ia), ("C 시드 2", ic)]
fig, ax = plt.subplots(4, 9, figsize=(13.5, 6.4))
for r in range(4):
    for c in range(9):
        name, im = cols[c // 3]
        ax[r, c].imshow(im[r, c % 3], cmap="gray", vmin=-1, vmax=1); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0 and c % 3 == 1: ax[r, c].set_title(name, fontsize=13)
    ax[r, 0].set_ylabel(materials.NAMES[r], fontsize=13, rotation=0, labelpad=22, va="center")
fig.suptitle("같은 시작 노이즈에서 만든 그림 (그림 만드는 걸음 50). A와 C는 같은 칸끼리 짝이다", fontsize=12)
fig.tight_layout(); fig.savefig(out / "ac_s2.png", dpi=110)
print(out / "ac_s2.png")
