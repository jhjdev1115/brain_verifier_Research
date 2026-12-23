"""Train the toy model once (baseline A only) and save what the figures need.
python train_tiny.py STEPS OUT.npz [module:Class]   the last argument swaps in your own network, e.g. mynet:MyNet"""
import importlib, sys, time
import numpy as np, torch
import materials, tiny
steps = int(sys.argv[1]); out = sys.argv[2]
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
x, y = materials.dataset(1500, seed=0)
x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
Net = getattr(importlib.import_module(sys.argv[3].split(":")[0]), sys.argv[3].split(":")[1]) if len(sys.argv) > 3 else tiny.TinyUNet
m = Net().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
ema = {k: v.clone() for k, v in m.state_dict().items()}
n = sum(p.numel() for p in m.parameters()); losses = []; snaps = {}; t0 = time.time()
ask = torch.arange(4, device=dev).repeat_interleave(5)
def gen(keep=()):
    cur = {k: v.clone() for k, v in m.state_dict().items()}; m.load_state_dict(ema); m.eval()
    r = tiny.sample(m, ask, generator=torch.Generator().manual_seed(1), keep=keep); m.load_state_dict(cur); m.train(); return r
for s in range(1, steps + 1):
    i = torch.randint(0, len(x), (64,), device=dev)
    losses.append(tiny.train_step(m, opt, x[i], y[i]))
    d = min(0.999, (1 + s) / (10 + s))
    for k, v in m.state_dict().items(): ema[k].mul_(d).add_(v, alpha=1 - d)
    if s in (100, 500, 2000): snaps[s] = gen().cpu().numpy()
    if s in (20, 200) or s % 1000 == 0: print(s, round(np.mean(losses[-100:]), 4), round(time.time() - t0, 1), flush=True)
final, kept = gen(keep=(0, 10, 20, 30, 35, 40, 45, 49))
np.savez_compressed(out, losses=losses, final=final.cpu().numpy(), n_params=n, seconds=time.time() - t0,
    snap100=snaps.get(100), snap500=snaps.get(500), snap2000=snaps.get(2000),
    kept_t=[k[0] for k in kept], kept_xt=np.stack([k[1].numpy() for k in kept]), kept_x0=np.stack([k[2].numpy() for k in kept]))
torch.save(ema, out.replace(".npz", ".pt"))
print("params", n, "sec", time.time() - t0)
