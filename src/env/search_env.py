"""SearchEnv (execution plan 5.4): budgeted search over a grid of tiles with paid MR/HR looks.

Episode: LR scores are free for every tile at reset. Each step buys one look at a tile:
MR (cost 1.0) if the tile has not been bought before, or HR (cost 4.0) if it has not been
bought at HR. A target counts as found when its tile is bought at HR and the ground truth
says a target is present (+1 reward, once per tile). The budget is
budget_fraction x N x cost(HR). The episode terminates when no action is affordable or
every tile has been bought at HR (both mean the action mask is empty).

Observations use the region's own grid (N = grid_h x grid_w tiles, row-major); no code may
assume 12 x 12. See src/env/wrappers.py for a padded, PPO-ready view.

Interpretations of the contract are listed in docs/INTERFACE.md.
"""
from __future__ import annotations

import copy
import pathlib

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

from .scorer_stub import StubScorer

TIERS = ("MR", "HR")
_EPS = 1e-9


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def _split_for(fold, test_fold, k):
    if fold == test_fold:
        return "test"
    if fold == (test_fold + 1) % k:
        return "val"
    return "train"


def d4_permutation(h, w, k):
    """One of the 8 grid symmetries. Returns (perm, new_h, new_w) where new tile i shows
    original tile perm[i]. k in 0..7: rotations by k % 4 quarter turns, flipped if k >= 4."""
    g = np.arange(h * w).reshape(h, w)
    g = np.rot90(g, k % 4)
    if k >= 4:
        g = np.fliplr(g)
    return g.reshape(-1).copy(), g.shape[0], g.shape[1]


class SearchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config_path="configs/default.yaml", split="train", scorer=None, strength=1.0, *,
                 test_fold=None, variants=None, augment=False, processed_dir=None, region_ids=None):
        """
        split      : 'train', 'val', 'test', 'test_crossdata' (DOTA primary), 'test_crossdata_excluded'
                     (DOTA images removed by the blur rule), or a list of these.
        scorer     : TileScorer; defaults to the Stage 1 stub.
        strength   : degradation strength, passed through for logging (the stub ignores it).
        test_fold  : which fold is 'test' (default from config). val = the next fold.
        variants   : include shifted-grid augmentation variants (default: True only for train).
        augment    : random grid flip/rotation at reset (training only; never for evaluation).
        region_ids : optional explicit list of regions (overrides split selection).
        """
        super().__init__()
        self.cfg = load_config(config_path)
        self.split = split
        self.strength = float(strength)
        self.costs = {t: float(self.cfg["tiers"][t]["cost"]) for t in TIERS}
        self.augment = bool(augment)
        k = int(self.cfg.get("folds", {}).get("k", 5))
        self.test_fold = int(self.cfg.get("folds", {}).get("test_fold", 0) if test_fold is None else test_fold)
        if variants is None:
            variants = split == "train" or (not isinstance(split, str) and list(split) == ["train"])

        proc = pathlib.Path(processed_dir or self.cfg["paths"]["processed"])
        R = pd.read_parquet(proc / "regions.parquet")
        T = pd.read_parquet(proc / "tiles.parquet", columns=["region_id", "tile_id", "y_present", "y_count"])

        if "fold" in R.columns:  # recompute split so the CV test fold can rotate
            cross = R["split"].astype(str).str.startswith("test_crossdata")
            R.loc[~cross, "split"] = [_split_for(int(f), self.test_fold, k) for f in R.loc[~cross, "fold"]]
        if region_ids is not None:
            R = R[R["region_id"].isin(set(region_ids))]
        else:
            splits = [split] if isinstance(split, str) else list(split)
            R = R[R["split"].isin(splits)]
            if not variants and "variant" in R.columns:
                R = R[R["variant"] == 0]
        if R.empty:
            raise ValueError(f"No regions for split={split!r} (test_fold={self.test_fold}).")
        self.split = split if isinstance(split, str) else "+".join(split)

        T = T[T["region_id"].isin(set(R["region_id"]))].sort_values(["region_id", "tile_id"])
        self.regions = {}
        rid_arr = T["region_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, rid_arr[1:] != rid_arr[:-1]])
        ends = np.r_[starts[1:], len(rid_arr)]
        y_all = T["y_present"].to_numpy(np.int8)
        c_all = T["y_count"].to_numpy(np.int32)
        meta = R.set_index("region_id")
        for s, e in zip(starts, ends):
            rid = rid_arr[s]
            m = meta.loc[rid]
            n = int(m["grid_h"]) * int(m["grid_w"])
            assert e - s == n, f"{rid}: {e - s} tiles but grid {m['grid_h']}x{m['grid_w']}"
            self.regions[rid] = dict(grid=(int(m["grid_h"]), int(m["grid_w"])), y=y_all[s:e].copy(),
                                     count=c_all[s:e].copy(),
                                     source_image=m.get("source_image", rid), dataset=m.get("dataset", ""),
                                     split=m.get("split", ""))
        self.region_ids = sorted(self.regions)

        if scorer is None:
            st = self.cfg["stub_scorer"]
            scorer = StubScorer({r: v["y"] for r, v in self.regions.items()}, st["m"], st["s"])
        self.scorer = scorer
        self._s = None  # episode state

    # ------------------------------------------------------------------ episode
    def reset(self, *, region_id=None, budget_fraction=0.10, seed=0, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)
        if region_id is None:
            region_id = self.region_ids[int(rng.integers(len(self.region_ids)))]
        reg = self.regions[region_id]
        h, w = reg["grid"]
        n = h * w
        if hasattr(self.scorer, "set_seed"):
            self.scorer.set_seed(seed)
        ids = np.arange(n)
        sc = {t: np.asarray(self.scorer.score(region_id, ids, t), dtype=np.float32) for t in ("LR", "MR", "HR")}

        perm = np.arange(n)
        if self.augment:
            perm, h, w = d4_permutation(h, w, int(rng.integers(8)))
        budget = float(budget_fraction) * n * self.costs["HR"]
        self._s = dict(
            region_id=region_id, budget_fraction=float(budget_fraction), seed=int(seed),
            grid=(h, w), perm=perm, y=reg["y"][perm].copy(),
            lr=sc["LR"][perm], mr=sc["MR"][perm], hr=sc["HR"][perm],
            best=np.full(n, np.nan, np.float32), queried=np.zeros(n, np.int8),
            found=np.zeros(n, bool), budget=budget, spent=0.0, step=0,
        )
        return self._obs(), self._info(None)

    def step(self, action):
        s = self._s
        if s is None:
            raise RuntimeError("call reset() first")
        tile, tier = self.decode_action(action)
        mask = self._mask()
        if not (0 <= tile < len(s["y"])) or not mask[tile, TIERS.index(tier)]:
            raise ValueError(f"invalid action {(tile, tier)}: masked (already bought or unaffordable)")
        cost = self.costs[tier]
        s["spent"] += cost
        s["step"] += 1
        score = float((s["mr"] if tier == "MR" else s["hr"])[tile])
        s["best"][tile] = score
        s["queried"][tile] = 1 if tier == "MR" else 2
        hit = tier == "HR" and bool(s["y"][tile]) and not s["found"][tile]
        if hit:
            s["found"][tile] = True
        obs = self._obs()
        terminated = not obs["action_mask"].any()
        last = dict(tile=int(tile), orig_tile=int(s["perm"][tile]), tier=tier, cost=cost, hit=bool(hit), score=score)
        return obs, float(hit), terminated, False, self._info(last)

    def privileged(self):
        """Ground-truth y_present (N,), in the current (possibly augmented) tile order.
        Training labels and metrics only; never give it to a deployed policy."""
        return self._s["y"].astype(np.int8).copy()

    # ------------------------------------------------------------------ helpers
    def decode_action(self, action):
        """Accepts (tile_id, 'MR'|'HR'), (tile_id, 0|1) or a flat int a = 2*tile + (0 MR, 1 HR)."""
        if isinstance(action, (tuple, list, np.ndarray)) and len(action) == 2:
            tile, tier = action
            if not isinstance(tier, str):
                tier = TIERS[int(tier)]
            return int(tile), tier
        a = int(action)
        return a // 2, TIERS[a % 2]

    @staticmethod
    def encode_action(tile, tier):
        return 2 * int(tile) + TIERS.index(tier)

    def _mask(self):
        s = self._s
        left = s["budget"] - s["spent"]
        q = s["queried"]
        return np.stack([(q == 0) & (left + _EPS >= self.costs["MR"]),
                         (q < 2) & (left + _EPS >= self.costs["HR"])], axis=1)

    def _obs(self):
        s = self._s
        return dict(grid_shape=np.array(s["grid"], np.int32), lr_score=s["lr"].copy(), best_score=s["best"].copy(),
                    queried=s["queried"].copy(), budget_left=float(s["budget"] - s["spent"]),
                    costs=dict(self.costs), action_mask=self._mask())

    def _info(self, last):
        s = self._s
        return dict(spent=float(s["spent"]), n_found=int(s["found"].sum()), found_mask=s["found"].copy(),
                    step=int(s["step"]), budget=float(s["budget"]), n_targets=int(s["y"].sum()),
                    region_id=s["region_id"], last=last)

    # ------------------------------------------------------------------ branching (VOI rollouts)
    def get_state(self):
        """Snapshot of the episode, for branching rollouts (P3's VOI labels)."""
        return copy.deepcopy(self._s)

    def set_state(self, state):
        self._s = copy.deepcopy(state)
        return self._obs()

    @property
    def tile_map(self):
        """Current tile index -> original tile_id in tiles.parquet (identity unless augmented)."""
        return self._s["perm"].copy()
