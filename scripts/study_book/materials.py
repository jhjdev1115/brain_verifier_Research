"""Procedural toy materials (64x64 gray) for the study book. No downloaded images."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

NAMES = ["천", "나무", "가죽", "돌"]
S = 64
YY, XX = np.mgrid[0:S, 0:S].astype(np.float64)


def norm(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def noise(rng, sigma):
    return norm(gaussian_filter(rng.standard_normal((S, S)), sigma, mode="wrap"))


def fabric(rng):
    p = rng.uniform(7, 10)
    a = rng.uniform(-0.2, 0.2)
    u = (XX * np.cos(a) + YY * np.sin(a)) / p + rng.uniform()
    v = (-XX * np.sin(a) + YY * np.cos(a)) / p + rng.uniform()
    over = (np.floor(u) + np.floor(v)) % 2
    fu, fv = u % 1, v % 1
    warp = np.sin(np.pi * fu) * (0.55 + 0.45 * np.sin(np.pi * fv))
    weft = np.sin(np.pi * fv) * (0.55 + 0.45 * np.sin(np.pi * fu))
    return norm(np.where(over == 1, warp, weft)) + 0.18 * noise(rng, 0.6)


def wood(rng):
    f = rng.uniform(0.07, 0.13)
    bend = noise(rng, (14, 5)) * rng.uniform(1.0, 2.0)
    x = XX + bend + 0.05 * YY * rng.uniform(-1, 1)
    ring = np.sin(2 * np.pi * (x * f + rng.uniform()))
    ring = np.sign(ring) * np.abs(ring) ** 0.7
    fiber = noise(rng, (7, 0.5))
    return norm(ring + 0.55 * fiber)


def leather(rng):
    n = int(rng.integers(55, 80))
    pts = rng.uniform(0, S, (n, 2))
    tiled = np.concatenate([pts + [dx * S, dy * S] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    d, _ = cKDTree(tiled).query(np.stack([YY.ravel(), XX.ravel()], 1), k=2)
    ridge = np.clip((d[:, 1] - d[:, 0]).reshape(S, S) / 2.6, 0, 1)
    return norm(ridge + 0.12 * noise(rng, 2)) + 0.12 * noise(rng, 0.6)


def stone(rng):
    base = noise(rng, 5) + 0.9 * noise(rng, 2) + 0.7 * noise(rng, 0.9)
    specks = (noise(rng, 0.9) > 1.5) * -1.6 + (noise(rng, 1.0) > 1.6) * 1.3
    return norm(base + specks)


FUNCS = [fabric, wood, leather, stone]


def sample(k, rng):
    """One image in [-1, 1]."""
    return np.clip(FUNCS[k](rng) / 2.5, -1, 1).astype(np.float32)


def dataset(n_per, seed=0):
    rng = np.random.default_rng(seed)
    x = np.stack([sample(k, rng) for k in range(4) for _ in range(n_per)])
    return x[:, None], np.repeat(np.arange(4), n_per)
