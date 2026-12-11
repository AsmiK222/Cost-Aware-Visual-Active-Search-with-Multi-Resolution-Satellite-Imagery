"""Random baseline: uniformly random among all valid (tile, tier) actions."""
import numpy as np

from .base import valid_actions


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, obs, budget):
        pass

    def act(self, obs, belief_maps, voi=None):
        acts = valid_actions(obs["action_mask"])
        return acts[int(self.rng.integers(len(acts)))] if acts else None
