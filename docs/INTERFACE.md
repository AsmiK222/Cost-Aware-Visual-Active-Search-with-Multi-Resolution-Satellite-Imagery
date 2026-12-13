# INTERFACE.md: environment, scorer, belief, policy, logs and results (M0)

Owner: P1. Implements execution plan sections 5.2 to 5.9. Where the plan leaves a choice
open, the choice made is marked **Interpretation**. Changing any of this needs a
CHANGELOG entry.

## Quick start

```python
from src.env.search_env import SearchEnv
from src.belief.naive import NaiveBelief
from src.policies.random_policy import RandomPolicy

env = SearchEnv("configs/default.yaml", split="val")            # stub scorer by default
obs, info = env.reset(region_id=None, budget_fraction=0.10, seed=0)   # None: random region
belief, policy = NaiveBelief(), RandomPolicy(seed=0)
belief.reset(obs["grid_shape"], obs["lr_score"])
done = False
while not done:
    tile, tier = policy.act(obs, belief.maps())                   # tier is "MR" or "HR"
    obs, reward, done, _, info = env.step((tile, tier))
    belief.update(tile, tier, info["last"]["score"])
print(info["n_found"], "of", info["n_targets"], "targets for", info["spent"])
```

Command line (from the project folder):
```
python -m pytest -q tests                                   # 29 tests
python scripts/bench_env.py --split val                     # speed
python -m src.eval.runner --policy random --split val       # results/stage1/val_fold0/
python -m src.eval.runner --policy lr_greedy --split val
python -m src.eval.runner --policy oracle --split val
python -m src.eval.runner --policy random --split test_crossdata --log-episodes 3
```

## 1. SearchEnv (`src/env/search_env.py`, plan 5.4)

`SearchEnv(config_path, split='train', scorer=None, strength=1.0, *, test_fold=None,
variants=None, augment=False, processed_dir=None, region_ids=None)`

| Argument | Meaning |
|---|---|
| `split` | `train`, `val`, `test`, `test_crossdata` (DOTA primary), `test_crossdata_excluded` (DOTA removed by the blur rule; sensitivity only), or a list of splits to pool |
| `scorer` | a TileScorer; default is the Stage 1 stub |
| `test_fold` | which fold is `test` (default `folds.test_fold` in the config). `val` = next fold, `train` = the other three. **Interpretation:** the split is recomputed from the `fold` column, so CV rotation needs no rebuild. |
| `variants` | include shifted-grid augmentation regions. Default: on for `train` only. Never use them for evaluation. |
| `augment` | random grid flip or rotation (8 symmetries) at each reset. Training only. Rotations swap grid height and width. |
| `region_ids` | explicit list of regions, overriding `split` |

`reset(*, region_id=None, budget_fraction=0.10, seed=0)` returns `(obs, info)`. With no
`region_id`, a region is drawn from the split with the seed.

`step(action)` accepts `(tile_id, 'MR'|'HR')`, `(tile_id, 0|1)` or a flat integer
`a = 2 * tile_id + (0 for MR, 1 for HR)` (**Interpretation**, for PPO). A masked action
raises `ValueError`.

**Observation** (all arrays length N = grid_h x grid_w, row-major tile order):

| Key | Type | Meaning |
|---|---|---|
| `grid_shape` | int32 (2,) | (grid_h, grid_w); never assume 12 x 12 |
| `lr_score` | float32 (N,) | free LR score per tile |
| `best_score` | float32 (N,) | latest score from the highest tier bought, NaN if none |
| `queried` | int8 (N,) | 0 none, 1 MR, 2 HR |
| `budget_left` | float | budget minus spend |
| `costs` | dict | `{'MR': 1.0, 'HR': 4.0}` (from the config) |
| `action_mask` | bool (N, 2) | column 0 MR, column 1 HR |

**Info:** `spent`, `n_found`, `found_mask`, `step` (contract) plus `budget`, `n_targets`,
`region_id` and `last` = `{tile, orig_tile, tier, cost, hit, score}` for the step just taken
(added; `orig_tile` is the tile_id in `tiles.parquet`, which differs only under augmentation).

**Rules**
- Budget = `budget_fraction x N x cost(HR)` (plan 4.4).
- **Interpretation:** MR is allowed only on a tile never bought before; HR at most once per
  tile (it may follow MR). Buying MR after HR is pointless and is masked.
- Reward +1 when a tile is bought at HR and holds a target (each tile counts once). No step
  penalty. MR never finds targets.
- The episode terminates when the action mask is empty: nothing affordable, or every tile
  bought at HR. **Interpretation:** while MR is still affordable but HR is not, the episode
  continues (MR can still change beliefs; it cannot add found targets).
- Scores for each (tile, tier) are fixed for the whole episode.

`privileged()` returns ground-truth `y_present` (N,) int8 in the current tile order.
For training labels and metrics only.

`get_state()` / `set_state(state)`: snapshot and restore an episode (deep copies), for
branching rollouts such as VOI labels. `tile_map`: current tile index to original tile_id.

**Speed** (synthetic data, one core): about 50,000 steps per second for the bare
environment and 31,000 with the belief update. Target: 20,000. Measure on your machine
with `scripts/bench_env.py`.

## 2. TileScorer (`src/env/scorer_stub.py`, plan 5.5)

`score(region_id, tile_ids, tier) -> np.ndarray` of probabilities, shape `(len(tile_ids),)`.
`tile_ids` are original tile_ids (as in `tiles.parquet`). The environment calls it once per
tier at reset for all tiles.

**Stub:** `logit = (+1 if target else -1) x m[tier] + N(0, s[tier]^2)`, returns
`sigmoid(logit)`, with m = {LR 0.5, MR 1.0, HR 2.0} and s = {LR 1.5, MR 1.0, HR 0.5} from the
config. Noise is deterministic in (episode seed, region_id, tier): the environment calls
`scorer.set_seed(seed)` at reset if the scorer has that method. The stub's output is a
monotone score, **not** a calibrated probability; P2's real scorer is calibrated.

A real scorer must also cover augmentation-variant region_ids if it is used for training.

## 3. BeliefModule (`src/belief/naive.py`, plan 5.6)

`reset(grid_shape, lr_scores)`, `update(tile_id, tier, score)`, `maps() -> (p_map, unc_map)`.
Stage 1 ships `NaiveBelief` ("last observation wins", entropy as uncertainty, no
spreading). P2's learned module replaces it with the same methods.

## 4. Policy (`src/policies/`, plan 5.7)

`reset(obs, budget)`, `act(obs, belief_maps, voi=None) -> (tile_id, tier)`.
**Interpretation:** `act` may return `None` to stop early; the runner then ends the
episode. Only reference policies use this.

| Policy | File | Role |
|---|---|---|
| `random` | `random_policy.py` | baseline: uniform over valid (tile, tier) actions |
| `lr_greedy` | `reference.py` | sanity check only: HR in descending belief order. Must beat Random. |
| `oracle` | `reference.py` | upper bound: HR on true targets only, then stop. Uses `privileged()`. |

## 5. PPO wrapper (`src/env/wrappers.py`, for P3)

`GridObsWrapper(env, belief=None, max_grid=None, budget_fractions=None, base_seed=0)`:
- observation float32 `(8, 12, 12)`: belief, uncertainty, LR score, queried-MR, queried-HR,
  best score, valid-tile mask, budget left / budget (constant);
- action `Discrete(288)` on the padded grid; `action_masks()` for MaskablePPO (padding is
  always masked);
- each `reset()` draws a region and a budget fraction from the config list, seeded by an
  episode counter (or pass `options={'region_id': ..., 'budget_fraction': ...}`).

## 6. Metrics (`src/eval/metrics.py`, plan 4.7)

found(s) is the number of target tiles bought at HR once spend reaches s; T is the number
of target tiles in the region; B is the budget.

| Metric | Definition |
|---|---|
| AUSC | `(1 / (B x T)) x integral_0^B found(s) ds`, step function, in [0, 1] |
| success | `found(B) / T` |
| cost_per_target | `spent / found` (NaN if nothing found) |
| upgrade_precision | HR buys on target tiles / all HR buys (NaN if no HR buys) |

Known answer (tested): B = 8, T = 2, hits at spend 4 and 8 gives AUSC = 4 / 16 = 0.25.
Confidence intervals use a 95 % bootstrap over **source images** (`src/eval/stats.py`).

## 7. Episode log (`src/eval/logger.py`, plan 5.8)

`episodes/{policy}/{region_id}_{budget_fraction}_{seed}.json` (**Interpretation:** the
plan's file name lost its underscores in formatting). Top level: `policy, region_id,
budget_fraction, seed, strength, steps`, plus added `grid_shape, budget, n_targets`. Each
step: `t, tile, tier, cost, spent, hit, score, p_map, unc_map, voi`, plus added `orig_tile`.

## 8. Results (`src/eval/runner.py`, plan 5.9)

`results/{stage}/{experiment}/{policy}.csv` with columns `region_id, budget_fraction, seed,
spent, found, ausc, cost_per_target, upgrade_precision`, then extra columns `n_targets,
success, steps, hr_buys, mr_buys, dataset, source_image`. Also `{policy}_summary.json`
(means and 95 % CIs per budget, and per dataset and budget), `{policy}_curves.csv` (mean
found/T at 21 spend fractions) and `success_vs_spend.png` with every policy in the folder.
Default experiment name: `{split}_fold{test_fold}`.

## 9. Degradation (`src/data/degrade.py`, plan 4.5 and 5.3)

`degrade(hr_tile, tier, strength=1.0, seed=0, *, params, gsd_native=0.3, family=None,
scene_seed=None) -> uint8 (h, w, 3)` at the tier's resolution (native mode: MR 64 px,
LR 32 px for a 256 px tile).

- Seeds: `tile_seed(region_id, tile_id, tier, strength, base_seed)` and
  `scene_seed_for(region_id)` (gain and bias are shared by all tiles of a scene).
- `params = load_params('configs/degradation.yaml')` refuses to load if the parameters were
  edited after freezing (`python -m src.data.degrade --freeze`).
- `tier_mode: native | fixed` in the YAML (open decision). `fixed` uses MR 1.2 m and LR 2.4 m
  for every image; it only ever downsamples.
- Families: `gaussian` (default) and `motion_jpeg` (shift tests); strengths 1.0, 1.5, 2.0.

Cache: `data/processed/degraded/{tier_mode}_{family}_s{strength}/{tier}/{region_id}/{tile_id}.png`
with a `manifest.json` holding the parameter hash (`scripts/build_degraded_cache.py`).
Canonical regions only; training variants are degraded on the fly with the same function.

## 10. Data tables (Stage 1)

`tiles.parquet` columns: `region_id, tile_id, row, col, y_present, y_count, partial_frac,
y_partial, px_y0, px_x0, frac_black`.
- `partial_frac`: largest share of any vessel box whose centre is in another tile (or outside
  the image) that lies inside this tile; `y_partial = partial_frac >= 0.10`. A typical
  scorer-training mask for fragment negatives: `(y_present == 0) & (y_partial == 1)`.
- `frac_black`: share of exactly black pixels (added by `export_hr_tiles.py`; NaN for tiles
  not exported, e.g. augmentation variants).

`images.parquet`: one row per source image with `fold` for every kept xView image (also those
without regions), so scorer training can use all training-fold images without leakage.
`tile_quality.parquet`: `frac_black, nodata_frac, sharpness, hf_ratio, brightness` per HR tile.
`configs/exclusions.yaml`: image keys excluded by `scripts/blur_rule.py`.

## 11. Config (`configs/default.yaml`, plan 5.2)

As in the plan, plus `folds` (k, test_fold, seed), `stub_scorer` (m, s) and `paths`
(processed, episodes, results).
