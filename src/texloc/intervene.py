"""Scale what a group of DiT blocks adds, only inside a denoising window (plan section 4.2).

h_out = h_in + alpha * (F_b(h_in) - h_in), where F_b runs the blocks of group b in order and
h_in is the hidden state entering the group. Hooks follow diffusers 0.43's Wan code: the
transformer gets `timestep` as a keyword and each block is called as
block(hidden_states, encoder_hidden_states, temb, rotary_emb). With CFG both forward
passes of a step get the same change.
"""
from __future__ import annotations

import math


class GridIntervention:
    def __init__(self, transformer):
        self.t: float | None = None
        self.handles = [transformer.register_forward_pre_hook(self._record_t, with_kwargs=True)]

    def _record_t(self, module, args, kwargs):
        self.t = float(kwargs["timestep"].flatten()[0])

    def add(self, blocks, b0: int, b1: int, alpha: float, t_lo: float = -math.inf, t_hi: float = math.inf):
        """Scale the update of blocks[b0:b1] by alpha while t_lo <= t < t_hi."""
        saved = {}

        def save_input(block, args):
            saved["h"] = args[0]

        def scale_update(block, args, out):
            if not (t_lo <= self.t < t_hi):
                return out
            return saved["h"] + alpha * (out - saved["h"])

        self.handles += [blocks[b0].register_forward_pre_hook(save_input),
                         blocks[b1 - 1].register_forward_hook(scale_update)]
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def block_groups(n_blocks: int = 30, n_groups: int = 6) -> list[tuple[int, int]]:
    """Equal contiguous groups: 30 blocks -> (0, 5), (5, 10), ..., (25, 30)."""
    if n_blocks % n_groups:
        raise ValueError(f"{n_blocks} blocks do not split into {n_groups} equal groups")
    size = n_blocks // n_groups
    return [(g * size, (g + 1) * size) for g in range(n_groups)]
