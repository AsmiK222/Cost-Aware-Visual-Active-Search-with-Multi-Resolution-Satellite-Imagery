"""Stage 1 stub TileScorer (execution plan 5.5).

logit = (+1 if target else -1) * m[tier] + N(0, s[tier]^2);  probability = sigmoid(logit).

Noise is deterministic in (episode seed, region_id, tier), so the same episode always
sees the same scores, and different seeds see different noise. Each tile's score for a
tier is fixed within an episode (an MR or HR look can be bought only once anyway).

Note: sigmoid(logit) is a monotone score, not a calibrated probability. Stage 2's real
scorer returns calibrated probabilities behind the same interface.
"""
from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

TIER_ID = {"LR": 0, "MR": 1, "HR": 2}


class TileScorer(Protocol):
    def score(self, region_id: str, tile_ids, tier: str) -> np.ndarray:
        """Probability that a target is present, shape (len(tile_ids),)."""


class StubScorer:
    def __init__(self, labels: dict, m: dict, s: dict):
        """labels: {region_id: y_present array (N,) in original tile order}."""
        self.labels = labels
        self.m = {k: float(v) for k, v in m.items()}
        self.s = {k: float(v) for k, v in s.items()}
        self._seed = 0
        self._cache = {}

    def set_seed(self, seed: int):
        """Called by SearchEnv.reset so noise depends on the episode seed."""
        if seed != self._seed:
            self._cache.clear()
        self._seed = int(seed)

    def _full(self, region_id, tier):
        key = (region_id, tier)
        if key not in self._cache:
            y = self.labels[region_id]
            rng = np.random.default_rng([self._seed, zlib.crc32(region_id.encode()), TIER_ID[tier]])
            logit = np.where(y > 0, 1.0, -1.0) * self.m[tier] + rng.normal(0.0, self.s[tier], size=y.shape)
            self._cache[key] = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def score(self, region_id, tile_ids, tier):
        return self._full(region_id, tier)[np.asarray(tile_ids)]
