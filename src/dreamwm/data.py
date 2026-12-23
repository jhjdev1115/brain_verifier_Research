"""Clip datasets: store simulator states, render frames on the fly.

Pixels would cost about 393 KB per 64x64x32 clip (39 GB for 100K clips), so
only object states are saved and frames are drawn in DataLoader workers.
"""
from __future__ import annotations

import numpy as np

from .render import PALETTE, render
from .worlds import BOX, FPS, G, WORLDS, sample_scene, simulate

MAX_BALLS = 3


def generate(n_clips: int, world_ids, n_frames: int = 32, seed: int = 0, ood: bool = False,
             n_balls: tuple[int, int] = (1, MAX_BALLS), switch_prob: float = 0.0) -> dict:
    """Simulate n_clips clips, cycling through world_ids so worlds stay balanced.

    Each clip has its own RNG stream (seed, i), so any clip can be regenerated
    alone. With switch_prob > 0 a clip may swap to another listed world
    somewhere in its middle half (for insight-latency tests).
    Padding: colors = -1 and NaN states for missing balls.
    """
    world_ids = list(world_ids)
    pos = np.full((n_clips, n_frames, MAX_BALLS, 2), np.nan, np.float32)
    vel = np.full_like(pos, np.nan)
    radii = np.full((n_clips, MAX_BALLS), np.nan, np.float32)
    colors = np.full((n_clips, MAX_BALLS), -1, np.int8)
    world = np.empty(n_clips, np.int8)
    switch_t = np.full(n_clips, -1, np.int16)
    switch_world = np.full(n_clips, -1, np.int8)

    for i in range(n_clips):
        rng = np.random.default_rng([seed, i])
        w = WORLDS[world_ids[i % len(world_ids)]]
        k = int(rng.integers(n_balls[0], n_balls[1] + 1))
        scene = sample_scene(rng, k, ood=ood)
        switch = None
        others = [j for j in world_ids if j != w.id]
        if others and rng.random() < switch_prob:
            t = int(rng.integers(n_frames // 4, 3 * n_frames // 4))
            switch = (t, WORLDS[int(rng.choice(others))])
            switch_t[i], switch_world[i] = switch[0], switch[1].id
        p, v = simulate(scene, w, n_frames, switch)
        pos[i, :, :k], vel[i, :, :k] = p, v
        radii[i, :k] = scene.radii
        colors[i, :k] = rng.choice(len(PALETTE), k, replace=False)   # independent of world
        world[i] = w.id

    return {"pos": pos, "vel": vel, "radii": radii, "colors": colors, "world": world,
            "switch_t": switch_t, "switch_world": switch_world,
            "meta": np.array([BOX, G, FPS, int(ood)], np.float32)}


def save(path, clips: dict) -> None:
    np.savez_compressed(path, **clips)


class ClipDataset:
    """Indexable set of rendered clips; works directly with torch DataLoader.

    Each item: frames uint8 (T, H, W, 3), world id, colors, states and switch info.
    """

    def __init__(self, path, size: int = 64, n_frames: int | None = None):
        with np.load(path) as z:
            self.clips = {k: z[k] for k in z.files}
        self.size = size
        self.n_frames = n_frames or self.clips["pos"].shape[1]

    def __len__(self) -> int:
        return len(self.clips["world"])

    def __getitem__(self, i: int) -> dict:
        c = self.clips
        pos = c["pos"][i, : self.n_frames]
        frames = render(pos, c["radii"][i], c["colors"][i], self.size)
        return {"frames": frames, "world": int(c["world"][i]), "colors": c["colors"][i].astype(np.int64),
                "pos": pos, "radii": c["radii"][i], "switch_t": int(c["switch_t"][i]),
                "switch_world": int(c["switch_world"][i])}
