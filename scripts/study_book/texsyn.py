"""Texture synthesis by matching Gram statistics of random multi-scale filters
(idea: Ustyuzhaninov et al.; Gatys et al. use a trained VGG instead)."""
import sys, numpy as np, torch, torch.nn.functional as F, materials
torch.manual_seed(0)
SIZES = (3, 5, 7, 11, 15, 23)
filters = []
for s in SIZES:
    f = torch.randn(96, 1, s, s); f = f - f.mean((2, 3), keepdim=True); filters.append(f / f.flatten(1).norm(dim=1)[:, None, None, None])
def stats(x):
    out = []
    for f in filters:
        h = F.relu(F.conv2d(F.pad(x, (f.shape[-1] // 2,) * 4, mode="circular"), f)).flatten(2)[0]
        out.append(h @ h.T / h.shape[1])
    return out
def synth(target, iters=250, seed=1):
    G = stats(target); x = (torch.randn(target.shape, generator=torch.Generator().manual_seed(seed)) * 0.3).requires_grad_()
    start = x.detach().clone(); opt = torch.optim.LBFGS([x], max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def close():
        opt.zero_grad(); l = sum(((a - b) ** 2).mean() / (b ** 2).mean() for a, b in zip(stats(x), G)) + 10 * (F.relu(x.abs() - 1) ** 2).mean(); l.backward(); return l
    first = close().item(); opt.step(close); return start, x.detach(), first, close().item()
rng = np.random.default_rng(5); res = {}
for k in range(4):
    t = torch.from_numpy(materials.sample(k, rng))[None, None]
    s, o, a, b = synth(t); print(materials.NAMES[k], round(a, 3), "->", round(b, 5), flush=True)
    res[f"t{k}"], res[f"s{k}"], res[f"o{k}"] = t[0, 0].numpy(), s[0, 0].numpy(), o[0, 0].numpy()
np.savez(sys.argv[1], **res)
from PIL import Image
g = np.concatenate([np.concatenate([np.pad(np.clip(res[f"{n}{k}"], -1, 1), 2, constant_values=1) for n in "tso"]) for k in range(4)], 1)
Image.fromarray(((g + 1) * 127.5).astype("uint8")).resize((g.shape[1] * 3, g.shape[0] * 3), 0).save(sys.argv[1].replace(".npz", ".png"))
