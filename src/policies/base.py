"""Policy interface (execution plan 5.7) and small helpers.

act() returns (tile_id, tier) with tier 'MR' or 'HR', or None to stop the episode early
(used by reference policies; the runner then ends the episode as truncated).
"""
from typing import Protocol

import numpy as np


class Policy(Protocol):
    name: str

    def reset(self, obs, budget): ...

    def act(self, obs, belief_maps, voi=None): ...


def valid_actions(mask):
    """All (tile_id, tier) pairs allowed by an (N, 2) action mask."""
    tiles, cols = np.nonzero(mask)
    return [(int(t), "MR" if c == 0 else "HR") for t, c in zip(tiles, cols)]
