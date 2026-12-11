"""Reference policies for checking the environment and reading curves. Not project baselines.

- LRGreedyPolicy (sanity check): buy HR on tiles in descending belief order, no MR. With any
  LR signal it must beat Random; if it does not, the scorer or environment is broken.
  (P2's OneShotTopK and ThresholdRule are the real non-learned baselines.)
- OraclePolicy (upper bound): uses ground truth to buy HR only on target tiles, then stops.
  Gives the best possible found(B) and AUSC for each region and budget.
"""
import numpy as np


class LRGreedyPolicy:
    name = "lr_greedy"

    def reset(self, obs, budget):
        pass

    def act(self, obs, belief_maps, voi=None):
        p, _ = belief_maps
        hr_ok = obs["action_mask"][:, 1]
        if not hr_ok.any():
            return None
        cand = np.where(hr_ok, p, -np.inf)
        return int(np.argmax(cand)), "HR"


class OraclePolicy:
    name = "oracle"

    def __init__(self, env):
        self.env = env

    def reset(self, obs, budget):
        pass

    def act(self, obs, belief_maps, voi=None):
        y = self.env.privileged()
        todo = np.flatnonzero((y == 1) & obs["action_mask"][:, 1])
        return (int(todo[0]), "HR") if len(todo) else None
