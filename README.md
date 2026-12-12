# Cost-Aware Visual Active Search with Multi-Resolution Satellite Imagery

Final-year project. An RL agent searches a satellite scene, split into tiles, for vessels.
Low-resolution views are free; medium and high-resolution looks cost money.

**All lower-resolution data is simulated from high-resolution images.**

## Setup (from a fresh clone)

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Raw data goes in `data/raw/xview` and `data/raw/dota` (see `docs/DATA.md` for where to get
it). `data/` is not in git.

## Stage 1 data build

```
python scripts/verify_xview.py --root data/raw/xview
python scripts/feasibility.py --xview data/raw/xview --dota data/raw/dota
python scripts/build_regions.py --xview data/raw/xview --dota data/raw/dota --offsets 4 --mode down_to --gsd-max 0.3
python scripts/spot_check.py --xview data/raw/xview
python scripts/export_hr_tiles.py
python scripts/blur_rule.py --write          # objective DOTA blur exclusions
python scripts/build_regions.py --xview data/raw/xview --dota data/raw/dota --offsets 4 --mode down_to --gsd-max 0.3
python scripts/export_hr_tiles.py
python scripts/resolution_sheet.py --xview data/raw/xview
```

## Stage 1 degradation (week 4)

```
python -m src.data.degrade --freeze
python scripts/degradation_grid.py
python scripts/degradation_grid.py --tier-mode fixed
python scripts/build_degraded_cache.py
```

## Stage 1 environment and evaluation (M0)

```
python -m pytest -q tests
python scripts/bench_env.py --split val
python -m src.eval.runner --policy random --split val
python -m src.eval.runner --policy lr_greedy --split val
python -m src.eval.runner --policy oracle --split val
```

## Documentation

- `docs/INTERFACE.md`: environment, scorer, belief, policy, metrics, logs and results contracts
- `docs/DATA.md`: datasets, provenance, statistics and quality checks
- `docs/CHANGELOG.md`: decisions and contract changes
- `docs/GATE0.md`: novelty check and the visual active search protocol
