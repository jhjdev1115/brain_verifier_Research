"""Short runnable examples printed in the study book. Run: python examples.py"""
import numpy as np
import torch
import torch.nn as nn
import materials


def ex_first_network():
    """1장: 곡선 하나를 배우는 가장 작은 신경망."""
    torch.manual_seed(0)
    x = torch.linspace(-3, 3, 200)[:, None]               # 입력 200개
    y = torch.sin(2 * x) + 0.1 * torch.randn_like(x)      # 정답

    net = nn.Sequential(                                  # 신경망
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)     # 고치는 도구
    log, snap = [], {0: net(x).detach()}  #hide

    for step in range(1, 1001):
        loss = ((net(x) - y) ** 2).mean()   # 1. 얼마나 틀렸나
        opt.zero_grad()                     #    지난번 계산 지우기
        loss.backward()                     # 2. 각 파라미터의 책임 계산
        opt.step()                          # 3. 조금 고치기
        log.append(loss.item())  #hide
        if step in (50, 1000):  #hide
            snap[step] = net(x).detach()  #hide
    return x, y, log, snap  #hide


def gram(features):
    """(채널, 높이, 너비) -> 채널끼리의 상관 (채널, 채널). 위치 정보는 사라진다."""
    c, h, w = features.shape
    f = features.reshape(c, h * w)
    return f @ f.T / (h * w)


def power_by_frequency(img, bins=32):
    """가로세로 방향을 무시하고, 무늬의 촘촘함별로 에너지를 잰다."""
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fft2((img - img.mean()) * win)) ** 2
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None])
    idx = np.minimum((r / 0.5 * bins).astype(int), bins)
    return np.bincount(idx.ravel(), p.ravel())[:bins] / np.bincount(idx.ravel())[:bins]


def scramble_phase(img, rng):
    """주파수별 세기는 그대로 두고 위상만 섞는다."""
    noise_phase = np.angle(np.fft.fft2(rng.standard_normal(img.shape)))
    return np.fft.ifft2(np.abs(np.fft.fft2(img)) * np.exp(1j * noise_phase)).real


def predictive_coding(x, U, steps=60, lr=0.1, prior=0.02):
    """9장: 상위 표현 r을 고쳐 가며 입력 x를 예측한다. U: (픽셀 수, 원인 수)."""
    r = np.zeros(U.shape[1])                     # 아직 아무 생각이 없다
    errors, preds = [], []  #hide
    for _ in range(steps):
        prediction = U @ r                       # 위 -> 아래: 예측
        error = x - prediction                   # 실제와의 차이
        r = r + lr * (U.T @ error - prior * r)   # 아래 -> 위: 생각 고치기
        errors.append((error ** 2).mean())  #hide
        preds.append(prediction)  #hide
    return r, np.array(errors), np.array(preds)  #hide


if __name__ == "__main__":
    _, _, log, _ = ex_first_network()
    print("첫 신경망 손실", round(log[0], 3), "->", round(log[-1], 4))
    rng = np.random.default_rng(0)
    img = materials.sample(0, rng).astype(float)
    s = scramble_phase(img, rng)
    a, b = power_by_frequency(img), power_by_frequency(s)
    print("위상을 섞은 뒤 스펙트럼 상관", round(np.corrcoef(np.log(a), np.log(b))[0, 1], 3))
    train = np.stack([materials.sample(2, rng)[:16, :16].ravel() for _ in range(2000)]).astype(float)
    mean = train.mean(0)
    U = np.linalg.svd(train - mean, full_matrices=False)[2][:60].T
    clean = materials.sample(2, rng)[:16, :16].ravel() - mean
    noisy = clean + 0.4 * rng.standard_normal(256)
    _, e, p = predictive_coding(noisy, U)
    print("예측 오차", round(e[0], 3), "->", round(e[-1], 3),
          "| 깨끗한 원본과의 차이: 입력", round(((noisy - clean) ** 2).mean(), 3), "예측", round(((p[-1] - clean) ** 2).mean(), 3))
    f = torch.randn(8, 32, 32)
    print("그램 행렬 모양", tuple(gram(f).shape))
