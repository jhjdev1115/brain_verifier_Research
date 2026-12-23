"""Does the feedback part of model C actually work? A short run that only checks the mechanics,
not whether it improves texture. python check_feedback.py [steps]"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import materials, tiny

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
x, y = materials.dataset(500, seed=0)
x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
m = tiny.TinyUNet(feedback=True).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=4e-4)


def relative_error(fb, xt, t, mat, told=None):
    """Error of the prediction / spread of the low-level features around each map's own mean.
    1 = no better than knowing each map's average. told: material name given to the feedback part only."""
    keep, hooks = {}, [fb.register_forward_hook(lambda mod, inp, out: keep.update(low=inp[1]))]
    if told is not None:
        c = m.time(tiny.time_embedding(t, m.ch)) + m.material(told)
        hooks.append(fb.register_forward_pre_hook(lambda mod, inp: (inp[0], inp[1], c)))
    with torch.no_grad(): m(xt, t, mat)
    for h in hooks: h.remove()
    low = keep["low"]
    return (fb.loss / (low - low.mean((2, 3), keepdim=True)).pow(2).mean()).item()


g = torch.Generator().manual_seed(5)
pick = torch.randperm(len(x), generator=g)[:64].to(dev)
tt = torch.randint(0, tiny.T, (64,), generator=g).to(dev)
xt = tiny.add_noise(x[pick], tt, torch.randn(64, 1, 64, 64, generator=g).to(dev))
for s in range(steps + 1):
    if s in (0, 100, 300, steps):
        e = [relative_error(f, xt, tt, y[pick]) for f in (m.fb2, m.fb1)]
        w = [relative_error(f, xt, tt, y[pick], told=(y[pick] + 1) % 4) for f in (m.fb2, m.fb1)]
        c = [f.correct.weight.abs().mean().item() for f in (m.fb2, m.fb1)]
        print(f"step {s}: 예측이 놓친 비율 32x32 {e[0]:.3f}, 64x64 {e[1]:.3f} | 틀린 재질이면 {w[0]:.3f}, {w[1]:.3f} | correct 크기 {c[0]:.5f}, {c[1]:.5f}", flush=True)
    i = torch.randint(0, len(x), (64,), device=dev)
    t = torch.randint(0, tiny.T, (64,), device=dev); eps = torch.randn_like(x[i])
    noise_loss = F.mse_loss(m(tiny.add_noise(x[i], t, eps), t, y[i]), eps)
    loss = noise_loss + 0.1 * (m.fb1.loss + m.fb2.loss)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    on = m(xt, tt, y[pick]); fb = m.fb1, m.fb2; m.fb1 = m.fb2 = None; off = m(xt, tt, y[pick]); m.fb1, m.fb2 = fb
print("부품을 껐을 때 출력이 달라진 정도", ((on - off).pow(2).mean() / on.pow(2).mean()).item(), "| 마지막 노이즈 손실", noise_loss.item())
