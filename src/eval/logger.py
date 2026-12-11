"""Episode logger in the execution plan 5.8 format (read by the demo).

File: episodes/{policy}/{region_id}_{budget_fraction}_{seed}.json
Top level: policy, region_id, budget_fraction, seed, strength, steps.
Each step: t, tile, tier, cost, spent, hit, score, p_map, unc_map, voi.
Added fields (safe to ignore): grid_shape, budget, n_targets at top level; orig_tile per step
(the tile_id in tiles.parquet; differs from tile only under training augmentation).
"""
import json
import pathlib


class EpisodeLogger:
    def __init__(self, policy, region_id, budget_fraction, seed, strength, grid_shape, budget, n_targets):
        self.rec = dict(policy=policy, region_id=region_id, budget_fraction=float(budget_fraction), seed=int(seed),
                        strength=float(strength), grid_shape=[int(x) for x in grid_shape], budget=float(budget),
                        n_targets=int(n_targets), steps=[])

    def log_step(self, t, last, spent, p_map, unc_map, voi=None):
        self.rec["steps"].append(dict(
            t=int(t), tile=last["tile"], orig_tile=last["orig_tile"], tier=last["tier"], cost=last["cost"],
            spent=float(spent), hit=bool(last["hit"]), score=float(last["score"]),
            p_map=[round(float(x), 4) for x in p_map], unc_map=[round(float(x), 4) for x in unc_map],
            voi=None if voi is None else float(voi)))

    def save(self, root="episodes"):
        d = pathlib.Path(root) / self.rec["policy"]
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{self.rec['region_id']}_{self.rec['budget_fraction']}_{self.rec['seed']}.json"
        f.write_text(json.dumps(self.rec))
        return f
