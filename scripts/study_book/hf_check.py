"""How much fine detail does the trained toy model keep? Energy above 0.25 cycles/pixel, relative to the
training material. python hf_check.py tiny.pt out.npz"""
import sys, time
import numpy as np, torch
import examples as ex, materials, tiny
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
m = tiny.TinyUNet().to(dev); m.load_state_dict(torch.load(sys.argv[1], map_location=dev)); m.eval()
r = np.random.default_rng(99); N = 40
real = np.stack([materials.sample(k, r) for k in range(4) for _ in range(2 * N)]).reshape(4, 2 * N, 64, 64).astype(float)
spec = lambda a: np.stack([ex.power_by_frequency(i) for i in a]); hi = lambda p: p[:, 16:].mean()
out = {"real": np.stack([spec(real[k]) for k in range(4)])}
print("real vs real (floor):", [round(hi(spec(real[k][:N])) / hi(spec(real[k][N:])), 2) for k in range(4)])
lab = torch.arange(4, device=dev).repeat_interleave(N)
for steps in (50, 250, 1000):
    t0 = time.time(); g = torch.Generator().manual_seed(7)
    x = torch.cat([tiny.sample(m, lab[i:i + 80], steps=steps, generator=g) for i in (0, 80)]).cpu().numpy()[:, 0].reshape(4, N, 64, 64).astype(float)
    out[f"gen{steps}"] = np.stack([spec(x[k]) for k in range(4)]); out[f"img{steps}"] = x[:, :3]
    print(steps, "steps: fine detail vs material", {materials.NAMES[k]: round(hi(out[f"gen{steps}"][k]) / hi(out["real"][k]), 2) for k in range(4)}, round(time.time() - t0), "s", flush=True)
np.savez(sys.argv[2], **out)
