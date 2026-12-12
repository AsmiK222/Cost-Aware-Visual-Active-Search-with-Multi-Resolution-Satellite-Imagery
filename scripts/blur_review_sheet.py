"""Blur review sheet: for each listed (or flagged) image, show its 3 most textured HR tiles,
so a person can decide by eye whether the image is genuinely blurry or just water-heavy.

Usage (from the project folder):
    python scripts/blur_review_sheet.py --dataset dota                 # all flagged DOTA images
    python scripts/blur_review_sheet.py --images P2740 P2709 P2285     # specific images
Writes results/stage1/blur_review_<dataset>.png
"""
import argparse
import pathlib

import pandas as pd
from PIL import Image

import tilelib as tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--dataset", default="dota")
    ap.add_argument("--images", nargs="*", help="image ids, e.g. P1427 or 1928.tif (default: flagged ones)")
    ap.add_argument("--factor", type=float, default=0.25, help="flag if sharpness < factor x dataset median")
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    Q = pd.read_parquet(P / "tile_quality.parquet")
    Q = Q[Q["region_id"].str.contains("_v0_")]
    keys = Q["region_id"].map(tl.region_key)
    q = Q.assign(dataset=[k[0] for k in keys], source_image=[k[1] for k in keys])
    q = q[q["dataset"] == a.dataset]
    img = q.groupby("source_image")["sharpness"].quantile(0.75)
    if a.images:
        keys = [f"{a.dataset}/{i}" for i in a.images]
    else:
        keys = img[img < a.factor * img.median()].sort_values().index.tolist()
    ref = img.median()

    cards = []
    for k in keys:
        s = q[(q["source_image"] == k) & (q["nodata_frac"] < 0.2)].sort_values("sharpness", ascending=False)
        tiles = [tl.label_strip(Image.open(P / "tiles_hr" / r.region_id / f"{r.tile_id}.png").convert("RGB"),
                                f"t{r.tile_id} sharp={r.sharpness:.0f}", h=16)
                 for r in s.head(a.per_image).itertuples()]
        if not tiles:
            continue
        row = tl.grid(tiles, cols=a.per_image, pad=2, bg=(255, 255, 255))
        cards.append(tl.label_strip(row, f"{k}   image sharpness {img.get(k, float('nan')):.0f}"
                                         f"  (dataset median {ref:.0f})", h=18))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"blur_review_{a.dataset}.png"
    tl.grid(cards, cols=2, pad=8).save(f)
    print(f"{len(cards)} images -> {f}")
    print("For each row: if even the most textured tiles look smeared (no crisp edges), add it to the drop list.")


if __name__ == "__main__":
    main()
