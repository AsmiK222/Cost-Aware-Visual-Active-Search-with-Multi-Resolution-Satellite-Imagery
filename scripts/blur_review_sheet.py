"""Blur review sheet: for each listed (or flagged) image, show its 3 most textured HR tiles,
so a person can decide by eye whether the image is genuinely blurry or just water-heavy.

Usage (from the project folder):
    python scripts/blur_review_sheet.py --dataset dota                 # all flagged DOTA images
    python scripts/blur_review_sheet.py --images P2740 P2709 P2285     # specific images
    python scripts/blur_review_sheet.py --zoom --images P2283 P2282 P2729 P1427 --ref-xview 2
        # pixel-scale view: 64 x 64 px crops around the strongest edges, enlarged 4x without
        # smoothing, so 1-pixel-sharp edges (genuine) can be told from soft ramps (enlarged)
Writes results/stage1/blur_review_<dataset>.png
"""
import argparse
import pathlib

import pandas as pd
from PIL import Image

import tilelib as tl


def strongest_crop(tile_img, size=64):
    """size x size crop centred on the strongest edges of the tile."""
    import numpy as np
    g = np.asarray(tile_img.convert("L"), dtype=np.float32)
    e = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]
    h = size // 2
    k = np.ones(size) / size
    sm = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, e)
    sm = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, sm)
    sm[:h], sm[-h:], sm[:, :h], sm[:, -h:] = 0, 0, 0, 0
    y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return tile_img.crop((x - h, y - h, x + h, y + h))


def zoom_sheet(P, q, keys, per_image):
    """Prefer tiles with the most vessels, so the crops show boats, not open water."""
    T = pd.read_parquet(P / "tiles.parquet", columns=["region_id", "tile_id", "y_count"])
    q = q.merge(T, on=["region_id", "tile_id"], how="left").fillna({"y_count": 0})
    rows = []
    for k in keys:
        s = q[(q["source_image"] == k) & (q["frac_black"] <= 0.001)].sort_values(
            ["y_count", "hf_ratio"], ascending=False)
        crops = []
        for r in s.head(per_image).itertuples():
            t = Image.open(P / "tiles_hr" / r.region_id / f"{r.tile_id}.png").convert("RGB")
            c = strongest_crop(t).resize((256, 256), Image.Resampling.NEAREST)
            crops.append(tl.label_strip(c, f"t{r.tile_id} {int(r.y_count)} vessel(s), 64 px crop x4", h=16))
        if crops:
            row = tl.grid(crops, cols=per_image, pad=2, bg=(255, 255, 255))
            rows.append(tl.label_strip(row, k, h=18))
    return tl.grid(rows, cols=2, pad=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--dataset", default="dota")
    ap.add_argument("--images", nargs="*", help="image ids, e.g. P1427 or 1928.tif (default: flagged ones)")
    ap.add_argument("--factor", type=float, default=0.25, help="flag if sharpness < factor x dataset median")
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--out", default="results/stage1")
    ap.add_argument("--zoom", action="store_true", help="pixel-scale crops instead of whole tiles")
    ap.add_argument("--ref-xview", type=int, default=0, help="add this many genuine xView images for comparison")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    Q = pd.read_parquet(P / "tile_quality.parquet")
    Q = Q[Q["region_id"].str.contains("_v0_")]
    keys = Q["region_id"].map(tl.region_key)
    q = Q.assign(dataset=[k[0] for k in keys], source_image=[k[1] for k in keys])
    qx = q[q["dataset"] == "xview"]
    q = q[q["dataset"] == a.dataset]
    img = q.groupby("source_image")["sharpness"].quantile(0.75)
    if a.images:
        keys = [f"{a.dataset}/{i}" for i in a.images]
    else:
        keys = img[img < a.factor * img.median()].sort_values().index.tolist()
    ref = img.median()
    if a.zoom:
        xs = qx.groupby("source_image")["hf_ratio"].quantile(0.9).sort_values()
        xkeys = list(xs.index[len(xs) // 2: len(xs) // 2 + a.ref_xview]) if a.ref_xview else []
        sheet = zoom_sheet(P, pd.concat([q, qx]), keys + xkeys, a.per_image)
        f = pathlib.Path(a.out) / f"blur_zoom_{a.dataset}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(f)
        print(f"{len(keys) + len(xkeys)} images -> {f}")
        print("Genuine 0.3 m imagery: edges change within 1-2 pixels. Enlarged imagery: edges ramp over "
              "several pixels and small details look like soft blobs.")
        return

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
