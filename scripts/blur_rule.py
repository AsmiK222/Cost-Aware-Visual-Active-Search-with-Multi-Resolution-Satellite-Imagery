"""Objective blur rule for the DOTA cross-dataset test (CHANGELOG 2026-12-11 (d)).

RULE, version 2 (proposed 2026-12-12; version 1 over-flagged, see CHANGELOG (e)):
  1-2. as below.
  3'. Threshold = 0.25 x the median DOTA image score (outlier rule within DOTA), because
      xView's raw sensor texture gives it much higher scores than smoothed Google Earth
      imagery, so an xView-based threshold measured processing, not enlargement.
  Version 1 (--reference xview_p01) is kept for comparison.

RULE, version 1 (2026-12-11):
  1. For every exported HR tile, hf_ratio = spectral power at 0.25-0.5 cycles/pixel divided
     by power at 0.05-0.25 cycles/pixel (tilelib.hf_ratio). Tiles more than 20 % exactly
     black are ignored.
  2. Image score = 90th percentile of its tiles' hf_ratio (its most detailed tiles), so a
     mostly-water image is judged by its docks, piers and shore.
  3. Threshold = 1st percentile of the xView image scores (xView is genuine 0.3 m imagery).
  4. A DOTA image whose score is below the threshold is excluded from the test set.
The rule uses HR pixels only, never model outputs, and is applied to the tiles of the
build that will be evaluated (same grid mode).

Writes configs/exclusions.yaml (key dota_blur) and results/stage1/blur_rule.csv, then
rebuild:  python scripts/build_regions.py ... (it reads configs/exclusions.yaml).

Usage (from the project folder):
    python scripts/blur_rule.py             # report only
    python scripts/blur_rule.py --write     # also write configs/exclusions.yaml
"""
import argparse
import datetime
import pathlib

import numpy as np
import pandas as pd
import yaml

TILE_Q = 0.90
REF_Q = 0.01
WITHIN_FACTOR = 0.25
MAX_BLACK = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--reference", choices=["dota_median", "xview_p01"], default="dota_median",
                    help="dota_median (v2): below 0.25 x DOTA median; xview_p01 (v1): below xView 1st percentile")
    ap.add_argument("--exclusions", default="configs/exclusions.yaml")
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    Q = pd.read_parquet(P / "tile_quality.parquet")
    if "hf_ratio" not in Q.columns:
        raise SystemExit("tile_quality.parquet has no hf_ratio: rerun scripts/export_hr_tiles.py with the new version.")
    import json
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from tilelib import region_key
    geom = json.loads((P / "regions_summary.json").read_text()).get("geometry_id")
    if "geometry_id" not in Q.columns:
        raise SystemExit("tile_quality.parquet comes from an older export without a geometry_id. Remove "
                         "configs/exclusions.yaml, rerun build_regions.py and export_hr_tiles.py, then this script.")
    Q = Q[Q["geometry_id"] == geom]
    if Q.empty:
        raise SystemExit("no tile measurements for the current build: rerun export_hr_tiles.py first")
    Q = Q[Q["region_id"].str.contains("_v0_")]
    keys = Q["region_id"].map(region_key)
    q = Q.assign(dataset=[k[0] for k in keys], source_image=[k[1] for k in keys])
    q = q[(q["frac_black"] <= MAX_BLACK) & q["hf_ratio"].notna()]
    img = (q.groupby(["dataset", "source_image"])["hf_ratio"]
           .agg(score=lambda s: s.quantile(TILE_Q), n_tiles="size").reset_index())
    xv = img[img["dataset"] == "xview"]["score"]
    dv = img[img["dataset"] == "dota"]["score"]
    if a.reference == "xview_p01":
        if len(xv) < 10:
            raise SystemExit("too few xView images to set the reference threshold")
        thr = float(np.quantile(xv, REF_Q))
        rule_txt = "below the 1st percentile of xView image scores (v1)"
    else:
        thr = WITHIN_FACTOR * float(dv.median())
        rule_txt = f"below {WITHIN_FACTOR} x the median DOTA image score (v2)"
    img["excluded"] = (img["dataset"] == "dota") & (img["score"] < thr)
    img = img.sort_values("score")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img.to_csv(out / "blur_rule.csv", index=False)

    d = img[img["dataset"] == "dota"]
    flagged = d[d["excluded"]]
    print(f"rule: {rule_txt} -> threshold {thr:.4f}")
    print(f"scores: DOTA median {dv.median():.4f} ({len(dv)} images) | xView median {xv.median():.4f}, min {xv.min():.4f}")
    if len(dv) < 40:
        print("WARNING: fewer DOTA images than expected. Were images already excluded when tiles were measured? "
              "Remove configs/exclusions.yaml, rebuild and re-export first.")
    print(f"DOTA images flagged: {len(flagged)} of {len(d)}")
    for r in flagged.itertuples():
        print(f"   {r.source_image:<14} score {r.score:.4f}  ({r.n_tiles} tiles)")
    near = d[~d["excluded"]].head(5)
    print("closest kept DOTA images:", ", ".join(f"{k.split('/')[1]} {v:.4f}" for k, v in zip(near.source_image, near.score)))
    ids = " ".join(k.split("/")[1] for k in list(flagged.source_image) + list(near.source_image))
    if ids:
        print(f"review by eye: python scripts/blur_review_sheet.py --images {ids}")

    if a.write:
        doc = {"rule": f"DOTA image excluded if the 90th percentile of its tiles' hf_ratio is {rule_txt} "
                       f"(scripts/blur_rule.py --reference {a.reference})",
               "threshold": round(thr, 6), "date": datetime.date.today().isoformat(),
               "dota_blur": sorted(flagged["source_image"].tolist())}
        pathlib.Path(a.exclusions).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.exclusions).write_text(yaml.safe_dump(doc, sort_keys=False))
        print(f"written: {a.exclusions}. Now rerun build_regions.py (it reads this file). Excluding images does "
              f"not change tile geometry, so export_hr_tiles.py needs no --overwrite.")


if __name__ == "__main__":
    main()
