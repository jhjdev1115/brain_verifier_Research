"""First real experiment: does the predictive-feedback block (model C) keep more fine detail than the baseline (A)?

  python compare_ac.py                     train A and C for seeds 0, 1, 2 (runs already saved are skipped), then print the table
  python compare_ac.py --models A C A56    also train the bigger baseline (more parameters than C); only worth it if C beats A

Everything except the block is held equal: with the same seed, A and C start from the same weights and see the same
batches, timesteps and noise, and their images are generated from the same starting noise."""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import examples as ex, materials, tiny

MODELS = {"A": dict(ch=48), "C": dict(ch=48, feedback=True), "A56": dict(ch=56)}
LAMBDA = 0.1          # weight of the prediction-practice loss, as in check_feedback.py
N_REAL = 400          # real images per material that the generated ones are compared with
SAMPLING = (50, 250)  # fine detail depends strongly on the number of sampling steps, so measure at two settings


def selfcheck():
    """The comparison is paired by seed, so with one seed A and C must start as the same function."""
    torch.manual_seed(0); a = tiny.TinyUNet(**MODELS["A"])
    torch.manual_seed(0); c = tiny.TinyUNet(**MODELS["C"])
    g = torch.Generator().manual_seed(1)
    x, t, m = torch.randn(2, 1, 64, 64, generator=g), torch.tensor([10, 900]), torch.tensor([0, 3])
    with torch.no_grad():
        assert torch.equal(a(x, t, m), c(x, t, m)), "같은 시드인데 A와 C의 출발점이 다르다"


def fine_detail(imgs):
    """Mean energy above 0.25 cycles/pixel (the same measure as hf_check.py)."""
    # shortcut: this is the amount of fine detail, not whether it is the right detail (leftover noise also counts);
    # add a texture-statistics distance before claiming that C is better.
    return float(np.mean([ex.power_by_frequency(i)[16:].mean() for i in imgs]))


def train(name, seed, steps, x, y, dev):
    torch.manual_seed(seed)                          # initial weights
    m = tiny.TinyUNet(**MODELS[name]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
    ema = {k: v.clone() for k, v in m.state_dict().items()}
    g = torch.Generator().manual_seed(1000 + seed)   # batches, timesteps, noise: the same for every model with this seed
    losses, t0 = [], time.time()
    for s in range(1, steps + 1):
        i = torch.randint(0, len(x), (64,), generator=g).to(dev)
        t = torch.randint(0, tiny.T, (64,), generator=g).to(dev)
        eps = torch.randn(64, 1, 64, 64, generator=g).to(dev)
        noise_loss = F.mse_loss(m(tiny.add_noise(x[i], t, eps), t, y[i]), eps)
        loss = noise_loss if m.fb1 is None else noise_loss + LAMBDA * (m.fb1.loss + m.fb2.loss)
        opt.zero_grad(); loss.backward(); opt.step()
        d = min(0.999, (1 + s) / (10 + s))
        for k, v in m.state_dict().items(): ema[k].mul_(d).add_(v, alpha=1 - d)
        losses.append(noise_loss.item())
        if s % 500 == 0 or s == steps:
            print(f"  {name} 시드 {seed}: {s}/{steps}걸음, 노이즈 손실 {np.mean(losses[-100:]):.4f}, {time.time() - t0:.0f}초", flush=True)
    m.load_state_dict(ema); m.eval()
    return m, ema, float(np.mean(losses[-200:])), time.time() - t0


@torch.no_grad()
def block_use(m, x, y, dev):
    """How much the output changes when the feedback blocks are switched off. 0 = the network ignores them."""
    g = torch.Generator().manual_seed(5)
    i = torch.randperm(len(x), generator=g)[:64].to(dev)
    t = torch.randint(0, tiny.T, (64,), generator=g).to(dev)
    xt = tiny.add_noise(x[i], t, torch.randn(64, 1, 64, 64, generator=g).to(dev))
    on = m(xt, t, y[i]); fb = m.fb1, m.fb2; m.fb1 = m.fb2 = None
    off = m(xt, t, y[i]); m.fb1, m.fb2 = fb
    return ((on - off).pow(2).mean() / on.pow(2).mean()).item()


@torch.no_grad()
def evaluate(m, n_gen, real_hi, dev):
    lab = torch.arange(4, device=dev).repeat_interleave(n_gen)
    out = {}
    for n in SAMPLING:
        g = torch.Generator().manual_seed(7)         # the same starting noise for every model
        img = torch.cat([tiny.sample(m, lab[i:i + 200], steps=n, generator=g) for i in range(0, len(lab), 200)])
        img = img.cpu().numpy()[:, 0].reshape(4, n_gen, 64, 64).astype(float)
        out[str(n)] = [fine_detail(img[k]) / real_hi[k] for k in range(4)]
    return out


def report(out, floor):
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("*_s*.json"))]
    assert len({r["steps"] for r in runs}) == 1, "학습 걸음 수가 다른 결과가 한 폴더에 섞여 있다"
    off = lambda r, n: float(np.mean(np.abs(np.array(r["detail"][n]) - 1)))   # too little and too much are both wrong
    print(f"\n학습 {runs[0]['steps']}걸음. 진짜 그림끼리 반씩 나눠 비교한 값(이만큼은 우연히 흔들린다): " + " ".join(f"{v:.3f}" for v in floor))
    for n in map(str, SAMPLING):
        print(f"\n[그림을 만드는 걸음 {n}] 미세한 무늬의 양. 진짜 = 1.000, 작으면 뭉개진 것이고 크면 노이즈가 남은 것")
        print("모델 시드 |  " + "   ".join(materials.NAMES) + " | 1에서 벗어난 정도")
        for r in runs:
            print(f"{r['model']:>4} {r['seed']:>3}  | " + " ".join(f"{v:.3f}" for v in r["detail"][n]) + f" | {off(r, n):.3f}")
        a = {r["seed"]: off(r, n) for r in runs if r["model"] == "A"}
        c = {r["seed"]: off(r, n) for r in runs if r["model"] == "C"}
        diff = [c[s] - a[s] for s in sorted(a) if s in c]
        if diff:
            print("C - A (벗어난 정도, 같은 시드끼리. 음수면 C가 진짜에 더 가깝다): " + " ".join(f"{v:+.3f}" for v in diff) + f" | 평균 {np.mean(diff):+.3f}"
                  + (f" | A의 시드 간 범위 {max(a.values()) - min(a.values()):.3f}" if len(a) > 1 else ""))
    print("\n모델 시드 | 노이즈 손실 | 부품을 껐을 때 출력 변화 | 파라미터 | 학습 시간")
    for r in runs:
        print(f"{r['model']:>4} {r['seed']:>3}  | {r['noise_loss']:.4f} | {r['block_use']:.4f} | {r['params']:,} | {r['seconds'] / 60:.1f}분")
    print("\n읽는 법(어림 규칙이고 통계 검정이 아니다): C - A가 모든 시드에서 음수이고, 그 크기가 A의 시드 간 범위보다 크면"
          "\nC가 낫다고 볼 만하다. 아니면 이 실험으로는 A와 C를 구별할 수 없다. '출력 변화'는 노이즈를 한 번 예측할 때의 값이다."
          "\n0이면 부품을 쓰지 않은 것이고, 작아 보여도 그림을 다 만드는 동안 쌓여서 더 커진다.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["A", "C"], choices=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--n", type=int, default=200, help="generated images per material")
    p.add_argument("--out", default=str(Path(__file__).parents[2] / "results" / "ac_toy"))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    selfcheck()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    x, y = materials.dataset(1500, seed=0)           # the same training images for every run
    x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    rng = np.random.default_rng(99)                  # real images the models never saw
    real = np.stack([materials.sample(k, rng) for k in range(4) for _ in range(N_REAL)]).reshape(4, N_REAL, 64, 64).astype(float)
    real_hi = [fine_detail(real[k]) for k in range(4)]
    floor = [fine_detail(real[k][:N_REAL // 2]) / fine_detail(real[k][N_REAL // 2:]) for k in range(4)]
    for seed in a.seeds:                             # seed by seed, so a complete A/C pair exists as early as possible
        for name in a.models:
            f = out / f"{name}_s{seed}.json"
            if f.exists(): print(f"{f.name}: 이미 있어서 건너뜀"); continue
            m, ema, noise_loss, sec = train(name, seed, a.steps, x, y, dev)
            res = dict(model=name, seed=seed, steps=a.steps, params=sum(q.numel() for q in m.parameters()), seconds=sec,
                       noise_loss=noise_loss, block_use=block_use(m, x, y, dev) if m.fb1 is not None else 0.0,
                       detail=evaluate(m, a.n, real_hi, dev))
            torch.save(ema, out / f"{name}_s{seed}.pt")
            f.write_text(json.dumps(res))            # written last: a run that was interrupted is redone
    report(out, floor)


if __name__ == "__main__":
    main()
