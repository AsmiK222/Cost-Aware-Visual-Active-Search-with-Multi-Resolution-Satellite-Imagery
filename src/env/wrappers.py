"""PPO-ready view of SearchEnv for P3 (MaskablePPO from sb3-contrib).

GridObsWrapper pads every region to max_grid (default 12 x 12) and returns:
  observation: float32 (8, H, W) channels
     0 belief p_map          1 uncertainty map       2 LR score
     3 queried-MR mask       4 queried-HR mask       5 best score (0 if none)
     6 valid-tile mask       7 budget left / budget  (constant channel)
  action: Discrete(2 * H * W), a = 2 * (r * W + c) + (0 MR, 1 HR) on the padded grid
  action_masks(): bool (2 * H * W,) for MaskablePPO (padding is always masked)

Belief: any object with the BeliefModule interface (reset/update/maps). Defaults to the
Stage 1 NaiveBelief; P2's learned module drops in unchanged.

Training sampling: each reset() picks a random region and a budget fraction from the
config list, using an internal episode counter as the seed, so runs are reproducible.
"""
import gymnasium as gym
import numpy as np

from src.belief.naive import NaiveBelief

N_CH = 8


class GridObsWrapper(gym.Wrapper):
    def __init__(self, env, belief=None, max_grid=None, budget_fractions=None, base_seed=0):
        super().__init__(env)
        self.H, self.W = max_grid or env.cfg["max_grid"]
        self.belief = belief or NaiveBelief()
        self.budget_fractions = list(budget_fractions or env.cfg["budget_fractions"])
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(N_CH, self.H, self.W), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2 * self.H * self.W)
        self._episode = 0
        self._base_seed = int(base_seed)
        self._obs = None

    # padded index <-> region tile index
    def _pad_index(self, h, w):
        r, c = np.divmod(np.arange(h * w), w)
        return r * self.W + c

    def reset(self, *, seed=None, options=None, **kw):
        options = dict(options or {})
        ep_seed = self._base_seed + self._episode if seed is None else seed
        rng = np.random.default_rng(ep_seed)
        bf = options.get("budget_fraction", kw.get("budget_fraction"))
        if bf is None:
            bf = self.budget_fractions[int(rng.integers(len(self.budget_fractions)))]
        obs, info = self.env.reset(region_id=options.get("region_id", kw.get("region_id")),
                                   budget_fraction=bf, seed=int(ep_seed))
        self._episode += 1
        h, w = obs["grid_shape"]
        if h > self.H or w > self.W:
            raise ValueError(f"grid {h}x{w} larger than max_grid {self.H}x{self.W}")
        self._idx = self._pad_index(h, w)
        self._inv = np.full(self.H * self.W, -1, np.int64)
        self._inv[self._idx] = np.arange(h * w)
        self._budget = info["budget"]
        self.belief.reset(obs["grid_shape"], obs["lr_score"])
        self._obs = obs
        return self._grid(obs), info

    def step(self, action):
        a = int(action)
        pad_tile, tier = divmod(a, 2)
        tile = int(self._inv[pad_tile])  # -1 for padding: SearchEnv rejects it
        obs, r, term, trunc, info = self.env.step((tile, tier))
        last = info["last"]
        self.belief.update(last["tile"], last["tier"], last["score"])
        self._obs = obs
        return self._grid(obs), r, term, trunc, info

    def action_masks(self):
        m = np.zeros((self.H * self.W, 2), bool)
        m[self._idx] = self._obs["action_mask"]
        return m.reshape(-1)

    def _grid(self, obs):
        p, u = self.belief.maps()
        q = obs["queried"]
        best = np.nan_to_num(obs["best_score"], nan=0.0)
        chans = [p, u, obs["lr_score"], (q == 1).astype(np.float32), (q == 2).astype(np.float32), best,
                 np.ones_like(p)]
        g = np.zeros((N_CH, self.H * self.W), np.float32)
        for k, ch in enumerate(chans):
            g[k, self._idx] = ch
        g[7, :] = obs["budget_left"] / self._budget if self._budget > 0 else 0.0
        return g.reshape(N_CH, self.H, self.W)
