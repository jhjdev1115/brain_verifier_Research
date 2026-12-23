"""Render ball states to small RGB frames.

Balls are anti-aliased discs on a black background. Colors come from a fixed
palette of well-separated hues and are assigned per clip independently of the
world, so a model cannot tell worlds apart by color (Kang et al. found models
match training cases by color before physics).
"""
from __future__ import annotations

import numpy as np

from .worlds import BOX

PALETTE = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],   # red, green, blue
    [1, 1, 0], [1, 0, 1], [0, 1, 1],   # yellow, magenta, cyan
    [1, 1, 1],                         # white
], dtype=np.float32)


def pixel_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    """World coordinates (x, y) of every pixel center, each (size, size)."""
    c = (np.arange(size, dtype=np.float32) + 0.5) * (BOX / size)
    x, y_down = np.meshgrid(c, c)
    return x, BOX - y_down


def render(pos: np.ndarray, radii: np.ndarray, colors: np.ndarray, size: int = 64) -> np.ndarray:
    """pos (T, N, 2), radii (N,), colors (N,) palette indices -> uint8 (T, size, size, 3).

    Balls whose color index is negative are padding and are skipped.
    """
    keep = np.asarray(colors) >= 0
    pos, radii, colors = pos[:, keep], np.asarray(radii)[keep], np.asarray(colors)[keep]
    x, y = pixel_grid(size)
    px = size / BOX
    dx = x[None, None] - pos[:, :, 0, None, None]
    dy = y[None, None] - pos[:, :, 1, None, None]
    dist_px = np.sqrt(dx * dx + dy * dy) * px                          # (T, N, H, W)
    cover = np.clip(radii[None, :, None, None] * px - dist_px + 0.5, 0.0, 1.0)
    img = np.einsum("tnhw,nc->thwc", cover, PALETTE[colors])
    return (np.clip(img, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
