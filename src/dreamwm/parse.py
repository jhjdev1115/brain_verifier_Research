"""Read physics back out of frames: frames -> ball tracks -> law estimates.

The same parser runs on simulator frames and on world-model rollouts, so a
rollout's laws can be judged without trusting any learned monitor. Labels for
"did this rollout break the rules" come from here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .render import PALETTE, pixel_grid
from .worlds import BOX, FPS, G

MIN_BRIGHT = 0.08   # pixel RGB norm below this is background
MIN_COS = 0.9       # pixel must point this close to a palette color
CONTACT_EPS = 0.15  # slack (world units): gravity alone changes a step by g*dt^2 ~ 0.1
# A teleport is an isolated jump far from anything it could have hit: a step
# longer than TELEPORT_MIN, more than TELEPORT_RATIO times both neighbouring
# steps, with no wall or ball within reach. A raw speed limit does not work: a
# light OOD ball hit by a heavy one truly moves up to ~6 units/frame, and one
# trapped between balls can be hit several times within a single frame.
TELEPORT_MIN = 2.0
TELEPORT_RATIO = 3.0


@dataclass
class Track:
    pos: np.ndarray    # (T, N, 2) world units, NaN where the ball was not found
    area: np.ndarray   # (T, N) world units^2
    parts: np.ndarray  # (T, N) connected blobs of the ball's color

    @property
    def radius(self) -> np.ndarray:
        """Per-ball radius from the median visible area, (N,)."""
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.nanmedian(self.area, axis=0) / math.pi)

    @classmethod
    def from_states(cls, pos: np.ndarray, radii: np.ndarray) -> "Track":
        """Ground-truth track straight from simulator states."""
        t, n = pos.shape[:2]
        area = np.broadcast_to(math.pi * np.asarray(radii) ** 2, (t, n)).copy()
        return cls(pos.astype(np.float64), area, np.ones((t, n), dtype=int))


def detect_colors(frame: np.ndarray, min_area_px: float = 4.0) -> np.ndarray:
    """Palette indices present in one frame, e.g. the first conditioning frame."""
    track = parse(frame[None], np.arange(len(PALETTE)))
    area_px = track.area[0] * (frame.shape[0] / BOX) ** 2
    return np.flatnonzero(np.nan_to_num(area_px) >= min_area_px)


def parse(frames: np.ndarray, colors: np.ndarray) -> Track:
    """frames (T, H, W, 3) uint8 or float in [0, 1]; colors (N,) palette indices."""
    f = frames.astype(np.float32)
    if frames.dtype == np.uint8:
        f /= 255.0
    t_len, size = f.shape[0], f.shape[1]
    colors = np.asarray(colors)

    norm = np.linalg.norm(f, axis=-1)
    unit = PALETTE / np.linalg.norm(PALETTE, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (f @ unit.T) / norm[..., None]                    # (T, H, W, P)
    assign = np.argmax(np.nan_to_num(cos, nan=-1.0), axis=-1)
    valid = (norm > MIN_BRIGHT) & (np.nan_to_num(cos.max(-1), nan=-1.0) > MIN_COS)

    pal = PALETTE[colors]                                         # (N, 3)
    alpha = np.clip((f @ pal.T) / (pal * pal).sum(1), 0.0, 1.0)   # coverage per ball
    w = np.where(valid[..., None] & (assign[..., None] == colors), alpha, 0.0)

    x, y = pixel_grid(size)
    area_px = w.sum(axis=(1, 2))                                   # (T, N)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.einsum("thwn,hw->tn", w, x) / area_px
        cy = np.einsum("thwn,hw->tn", w, y) / area_px
    pos = np.stack([cx, cy], axis=-1).astype(np.float64)
    pos[area_px < 1.0] = np.nan

    # Where two balls touch, blended edge pixels can look like a third palette
    # color (red + green = yellow), so only blobs of real size count as parts.
    parts = np.zeros((t_len, len(colors)), dtype=int)
    for t in range(t_len):
        for n in range(len(colors)):
            labels, k = ndimage.label(w[t, :, :, n] > 0.5)
            if k:
                sizes = np.bincount(labels.ravel())[1:]
                parts[t, n] = int((sizes >= max(4, 0.2 * sizes.max())).sum())
    return Track(pos, area_px * (BOX / size) ** 2, parts)


@dataclass
class LawEstimate:
    g: float                  # estimated signed vertical gravity
    gx: float                 # estimated horizontal gravity (should be ~0)
    n_free: int               # free-flight samples behind g
    energy_retention: float   # late / early mechanical energy (1 = elastic)
    events: dict              # name -> (T, N) bool: vanish, resize, split, teleport
    impossible_frac: float    # fraction of frames with any impossible event

    @property
    def any_impossible(self) -> bool:
        return self.impossible_frac > 0


def _window_min(x: np.ndarray) -> np.ndarray:
    """Min over frames t-1, t, t+1 for t = 1..T-2."""
    return np.minimum(np.minimum(x[:-2], x[1:-1]), x[2:])


def _reach(p: np.ndarray) -> np.ndarray:
    """Per-axis |displacement| of the larger of the two steps around frame t.

    p (T, N, 2) -> (T-2, N, 2).
    """
    step = np.abs(p[1:] - p[:-1])
    return np.maximum(step[:-1], step[1:])


def estimate_laws(track: Track, dt: float = 1.0 / FPS) -> LawEstimate:
    p, r = track.pos, track.radius
    t_len, n = p.shape[:2]
    events = _impossible_events(track)
    any_event = np.zeros(t_len, dtype=bool)
    for e in events.values():
        any_event |= e.any(axis=1)
    impossible = float(any_event.mean()) if t_len else 0.0
    if t_len < 3:
        return LawEstimate(math.nan, math.nan, 0, math.nan, events, impossible)

    # A contact inside frames t-1..t+1 means the clearance at one of those
    # frames is smaller than the motion toward the obstacle in a neighbouring
    # step. Motion is measured per axis for walls and relative for ball pairs,
    # so balls falling side by side are not excluded.
    with np.errstate(invalid="ignore"):
        acc = (p[2:] - 2 * p[1:-1] + p[:-2]) / dt ** 2           # (T-2, N, 2)
        reach = _reach(p)                                        # (T-2, N, 2)
        x, y = p[..., 0], p[..., 1]
        near = ((_window_min(np.minimum(x - r, BOX - x - r)) < reach[..., 0] + CONTACT_EPS)
                | (_window_min(np.minimum(y - r, BOX - y - r)) < reach[..., 1] + CONTACT_EPS))
        for i in range(n):
            for j in range(i + 1, n):
                rel = p[:, i] - p[:, j]
                gap = np.linalg.norm(rel, axis=-1) - r[i] - r[j]
                rel_reach = np.linalg.norm(_reach(rel[:, None])[:, 0], axis=-1)
                close = _window_min(gap) < rel_reach + CONTACT_EPS
                near[:, i] |= close
                near[:, j] |= close
    free = ~near & np.isfinite(acc).all(axis=-1)

    g = gx = math.nan
    ay, ax = acc[..., 1][free], acc[..., 0][free]
    if ay.size >= 3:
        med = np.median(ay)
        mad = np.median(np.abs(ay - med))
        keep = np.abs(ay - med) <= 5 * mad + 0.5
        g, gx = float(ay[keep].mean()), float(ax[keep].mean())

    return LawEstimate(g, gx, int(ay.size), _energy_retention(p, r, acc, g, dt),
                       events, impossible)


def _energy_retention(p, r, acc, g, dt) -> float:
    """Mean mechanical energy over the last quarter of usable frames / first quarter.

    A frame is usable when every ball moves smoothly around it (constant
    acceleration or at rest), so velocity from central differences is valid.
    """
    if not math.isfinite(g):
        return math.nan
    with np.errstate(invalid="ignore"):
        v = (p[2:] - p[:-2]) / (2 * dt)
        dev_free = np.linalg.norm(acc - np.array([0.0, g]), axis=-1)
        dev_rest = np.linalg.norm(acc, axis=-1)
        smooth = (np.minimum(dev_free, dev_rest) < 0.3 * G).all(axis=1)
        mass = math.pi * r ** 2
        y_ref = 0.0 if g <= 0 else BOX
        energy = (mass * (0.5 * (v ** 2).sum(-1) - g * (p[1:-1, :, 1] - y_ref))).sum(-1)
    e = energy[smooth & np.isfinite(energy)]
    if e.size < 4:
        return math.nan
    q = max(1, e.size // 4)
    early = e[:q].mean()
    return float(e[-q:].mean() / early) if early > 0 else math.nan


def _clearance(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Distance from each ball's surface to the nearest wall or other ball, (T, N)."""
    x, y = p[..., 0], p[..., 1]
    clear = np.minimum(np.minimum(x - r, BOX - x - r), np.minimum(y - r, BOX - y - r))
    n = p.shape[1]
    for i in range(n):
        for j in range(i + 1, n):
            gap = np.linalg.norm(p[:, i] - p[:, j], axis=-1) - r[i] - r[j]
            clear[:, i] = np.fmin(clear[:, i], gap)
            clear[:, j] = np.fmin(clear[:, j], gap)
    return clear


def _impossible_events(track: Track) -> dict:
    """Per-frame, per-ball events no world allows."""
    area = track.area
    with np.errstate(invalid="ignore"):
        ref = np.nanmedian(area[:3], axis=0)
        ratio = area / ref
        vanish = ~(ratio >= 0.4)            # also true when the ball is missing (NaN)
        resize = ratio > 1.6
        step = np.linalg.norm(track.pos[1:] - track.pos[:-1], axis=-1)       # (T-1, N)
        pad = np.full((1, step.shape[1]), np.nan)
        neighbour = np.fmax(np.vstack([pad, step[:-1]]), np.vstack([step[1:], pad]))
        # A hit can explain the jump only if something was within the distance
        # that this ball (in its other steps) or another ball was moving.
        moving = np.nan_to_num(np.fmax(step, neighbour))
        others = np.zeros_like(moving)
        for i in range(moving.shape[1]):
            if moving.shape[1] > 1:
                others[:, i] = np.delete(moving, i, axis=1).max(axis=1)
        scale = np.maximum(np.nan_to_num(neighbour), others)
        clear = _clearance(track.pos, track.radius)
        reachable = np.fmin(clear[:-1], clear[1:]) < scale + CONTACT_EPS
        teleport = np.zeros_like(vanish)
        teleport[1:] = (step > TELEPORT_MIN) & ~(step <= TELEPORT_RATIO * neighbour) & ~reachable
    split = track.parts > 1
    return {"vanish": vanish, "resize": resize, "split": split, "teleport": teleport}
