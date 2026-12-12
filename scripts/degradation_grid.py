"""Visual check of the degradation model (Stage 1, week 4).

For a few vessel tiles from each dataset shows: HR | MR | LR at strength 1.0 | LR 1.5 |
LR 2.0 | LR motion+JPEG. Low-resolution panels are enlarged (nearest neighbour) for viewing.
Each panel title gives the ground resolution in metres.

Usage (from the project folder):
    python scripts/degradation_grid.py                        # tier_mode from the config
    python scripts/degradation_grid.py --tier-mode fixed       # preview fixed-resolution tiers
Writes results/stage1/degradation_grid_<mode>_seed<seed>.png
"""
import argparse
import copy
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tilelib as tl  # noqa: E402
from src.data.degrade import degrade, load_params, scene_seed_for, tier_factor, tile_seed  # noqa: E402


def enlarge(arr, px):
    return Image.fromarray(arr).resize((px, px), Image.Resampling.NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/degradation.yaml")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--tier-mode", choices=["native", "fixed"], default=None)
    ap.add_argument("--per-dataset", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dota-max-gsd", type=float, default=None,
                    help="only DOTA tiles at or below this GSD (e.g. 0.2), to see where native and fixed tiers differ")
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    params = copy.deepcopy(load_params(a.config, check_hash=False))
    if a.tier_mode:
        params["tier_mode"] = a.tier_mode
    P = pathlib.Path(a.processed)
    R = pd.read_parquet(P / "regions.parquet")
    T = pd.read_parquet(P / "tiles.parquet")
    R = R[R["variant"] == 0]
    T = T[T["y_present"] == 1].merge(R[["region_id", "dataset", "gsd_effective"]], on="region_id")
    if a.dota_max_gsd is not None:
        T = T[(T["dataset"] != "dota") | (T["gsd_effective"] <= a.dota_max_gsd)]
    pick = pd.concat([g.sample(min(a.per_dataset, len(g)), random_state=a.seed) for _, g in T.groupby("dataset")])

    rows = []
    for t in pick.itertuples():
        hr = Image.open(P / "tiles_hr" / t.region_id / f"{t.tile_id}.png").convert("RGB")
        gsd = float(t.gsd_effective)
        px = hr.width
        ss = scene_seed_for(t.region_id)
        panels = [tl.label_strip(hr, f"HR {gsd:.2f} m ({t.dataset}, {t.y_count} vessel)", h=16)]
        for tier, s, fam in (("MR", 1.0, "gaussian"), ("LR", 1.0, "gaussian"), ("LR", 1.5, "gaussian"),
                             ("LR", 2.0, "gaussian"), ("LR", 1.0, "motion_jpeg")):
            arr = degrade(hr, tier, s, tile_seed(t.region_id, t.tile_id, tier, s), params=params,
                          gsd_native=gsd, family=fam, scene_seed=ss)
            m = gsd * tier_factor(tier, params, gsd)
            name = "motion+JPEG" if fam == "motion_jpeg" else f"s{s}"
            panels.append(tl.label_strip(enlarge(arr, px), f"{tier} {m:.2f} m {name} ({arr.shape[0]} px)", h=16))
        rows.append(tl.grid(panels, cols=len(panels), pad=2, bg=(255, 255, 255)))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_dotagsd{a.dota_max_gsd}" if a.dota_max_gsd is not None else ""
    f = out / f"degradation_grid_{params['tier_mode']}{tag}_seed{a.seed}.png"
    tl.grid(rows, cols=1, pad=8).save(f)
    print(f"{len(rows)} tiles -> {f}")


if __name__ == "__main__":
    main()
