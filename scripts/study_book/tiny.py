"""Tiny material-conditioned diffusion model used in the study book (parts are printed there)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- diffusion ----------
T = 1000
beta = torch.linspace(1e-4, 0.02, T)
abar = torch.cumprod(1 - beta, dim=0)          # 남아 있는 원본의 비율


def add_noise(x0, t, eps):
    a = abar.to(x0.device)[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


def train_step(model, opt, x0, material):
    t = torch.randint(0, T, (len(x0),), device=x0.device)
    eps = torch.randn_like(x0)                 # 정답이 될 노이즈
    xt = add_noise(x0, t, eps)
    noise_loss = F.mse_loss(model(xt, t, material), eps)
    # 모델이 forward에서 self.aux_loss를 남기면 0.1을 곱해 함께 학습한다. 없으면 전과 똑같다.
    loss = noise_loss + 0.1 * getattr(model, "aux_loss", 0.0)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return noise_loss.item()                   # 기록은 노이즈 손실만. 부품이 있든 없든 같은 잣대로 비교한다


@torch.no_grad()
def sample(model, material, steps=50, size=64, generator=None, keep=()):
    """DDIM: 순수한 노이즈에서 시작해 steps번 만에 이미지를 만든다."""
    dev = material.device
    x = torch.randn(len(material), 1, size, size, generator=generator).to(dev)
    ts = torch.linspace(T - 1, 0, steps).long().tolist()
    kept = []  #hide
    for i, t in enumerate(ts):
        a = abar[t].item()
        a_next = abar[ts[i + 1]].item() if i + 1 < steps else 1.0
        eps = model(x, torch.full((len(x),), t, device=dev), material)
        x0 = (x - math.sqrt(1 - a) * eps) / math.sqrt(a)      # 예상 완성본
        x0 = x0.clamp(-1.2, 1.2)
        eps = (x - math.sqrt(a) * x0) / math.sqrt(1 - a)
        if i in keep:  #hide
            kept.append((t, x.cpu(), x0.cpu()))  #hide
        x = math.sqrt(a_next) * x0 + math.sqrt(1 - a_next) * eps
    return (x, kept) if keep else x  #show:return x


# ---------- network ----------
def time_embedding(t, dim):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(cond, cout * 2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(c)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift     # 조건에 따라 특징 조절
        return self.conv2(F.silu(h)) + self.skip(x)  # 잔차 연결


class PredictiveFeedback(nn.Module):
    """상위 특징으로 하위 특징을 예측하고, 그 오차로 하위 특징을 고친다."""

    def __init__(self, c_high, c_low, cond):
        super().__init__()
        self.to_low = nn.Conv2d(c_high, c_low, 1)
        self.predict = ResBlock(c_low, c_low, cond)  # 재질 조건이 들어간다
        self.correct = nn.Conv2d(c_low, c_low, 3, padding=1)
        nn.init.zeros_(self.correct.weight)          # 처음에는 아무 일도 안 한다
        nn.init.zeros_(self.correct.bias)

    def forward(self, high, low, c):
        up = F.interpolate(high, size=low.shape[-2:], mode="nearest")
        prediction = self.predict(self.to_low(up), c)
        error = low - prediction                     # 실제 - 예측
        self.loss = (low.detach() - prediction).pow(2).mean()  # 예측 연습용
        return low + self.correct(error)


class TinyUNet(nn.Module):
    def __init__(self, ch=48, n_material=4, feedback=False):
        super().__init__()
        c1, c2, c3, cond = ch, ch * 2, ch * 3, ch * 4
        self.ch = ch
        self.time = nn.Sequential(nn.Linear(ch, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.material = nn.Embedding(n_material, cond)
        self.inp = nn.Conv2d(1, c1, 3, padding=1)
        self.enc1, self.enc2 = ResBlock(c1, c1, cond), ResBlock(c1, c2, cond)
        self.mid1, self.mid2 = ResBlock(c2, c3, cond), ResBlock(c3, c3, cond)
        self.dec2, self.dec1 = ResBlock(c3 + c2, c2, cond), ResBlock(c2 + c1, c1, cond)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 1, 3, padding=1))
        self.fb2 = PredictiveFeedback(c3, c2, cond) if feedback else None
        self.fb1 = PredictiveFeedback(c2, c1, cond) if feedback else None

    def forward(self, x, t, m):
        c = self.time(time_embedding(t, self.ch)) + self.material(m)

        low1 = self.enc1(self.inp(x), c)              # 64x64, 미세한 무늬
        low2 = self.enc2(F.avg_pool2d(low1, 2), c)    # 32x32
        high = self.mid1(F.avg_pool2d(low2, 2), c)    # 16x16, 큰 구조
        high = self.mid2(high, c)

        if self.fb2: low2 = self.fb2(high, low2, c)   # 모델 C에서만
        up = F.interpolate(high, scale_factor=2)
        h = self.dec2(torch.cat([up, low2], dim=1), c)

        if self.fb1: low1 = self.fb1(h, low1, c)      # 모델 C에서만
        up = F.interpolate(h, scale_factor=2)
        h = self.dec1(torch.cat([up, low1], dim=1), c)
        return self.out(h)
