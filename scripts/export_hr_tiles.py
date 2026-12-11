"""Export HR tiles to data/processed/tiles_hr/{region_id}/{tile_id}.png (Stage 1, week 3).

Each source image is opened once. Existing tiles are skipped, so the script can be
stopped and rerun. By default only canonical regions (variant 0) are exported; the
shifted training variants roughly triple disk use, so P2 can crop those on the fly
from the source images instead (pass --include-variants to export them anyway).

Usage (from the project folder):
    python scripts/export_hr_tiles.py --dry-run          # estimate disk use first
    python scripts/export_hr_tiles.py
"""
import argparse
import pathlib
import shutil
import time

import numpy as np
import pandas as pd
from PIL import Image

import tilelib as tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--include-variants", action="store_true")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="estimate tiles and disk use, write nothing")
    ap.add_argument("--sample-for-estimate", type=int, default=40)
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    R = pd.read_parquet(P / "regions.parquet")
    T = pd.read_parquet(P / "tiles.parquet")
    if not a.include_variants:
        R = R[R["variant"] == 0]
    T = T.merge(R[["region_id", "source_image", "image_file", "scale", "dataset"]], on="region_id")
    out = P / "tiles_hr"
    n_total = len(T)

    # estimate: crop a sample of tiles to a temp folder and measure PNG size
    est_dir = P / "_tile_size_estimate"
    est_dir.mkdir(parents=True, exist_ok=True)
    samp = T.sample(min(a.sample_for_estimate, n_total), random_state=0)
    sizes = []
    for img_key, g in samp.groupby("source_image"):
        img = tl.open_rgb(g["image_file"].iloc[0])
        for _, t in g.iterrows():
            f = est_dir / f"{len(sizes)}.png"
            tl.crop_tile(img, t["px_y0"], t["px_x0"], t["scale"], a.tile).save(f)
            sizes.append(f.stat().st_size)
    shutil.rmtree(est_dir)
    avg = sum(sizes) / max(1, len(sizes))
    free = shutil.disk_usage(P.resolve().anchor).free
    print(f"tiles to export: {n_total:,} in {R['region_id'].nunique()} regions "
          f"({'with' if a.include_variants else 'without'} augmentation variants)")
    print(f"estimated size: {n_total * avg / 1e9:.1f} GB (avg {avg / 1e3:.0f} KB per tile) | free on disk: {free / 1e9:.1f} GB")
    if a.dry_run:
        return
    if n_total * avg * 1.1 > free:
        raise SystemExit("Not enough free disk space for the export. Free some space first.")

    t0, done, skipped = time.time(), 0, 0
    quality = []
    groups = list(T.groupby("source_image"))
    for gi, (img_key, g) in enumerate(groups, 1):
        img = None
        for _, t in g.iterrows():
            f = out / t["region_id"] / f"{t['tile_id']}.png"
            if f.exists():
                tile_img = Image.open(f).convert("RGB")
                skipped += 1
            else:
                if img is None:
                    img = tl.open_rgb(g["image_file"].iloc[0])
                f.parent.mkdir(parents=True, exist_ok=True)
                tile_img = tl.crop_tile(img, t["px_y0"], t["px_x0"], t["scale"], a.tile)
                tile_img.save(f)
                done += 1
            quality.append(dict(region_id=t["region_id"], tile_id=t["tile_id"], **tile_quality(tile_img)))
        if gi % 10 == 0 or gi == len(groups):
            print(f"  images {gi}/{len(groups)} | tiles written {done:,} | skipped {skipped:,} | {time.time() - t0:.0f} s")

    written = sum(1 for _ in out.glob("*/*.png"))
    print(f"done. tiles on disk: {written:,} (expected at least {n_total:,})")

    Q = pd.DataFrame(quality)
    Q.to_parquet(P / "tile_quality.parquet", index=False)
    report_quality(Q, R)


def tile_quality(tile_img):
    """nodata_frac: share of (near-)black pixels; sharpness: variance of the Laplacian of
    the grey image (low = blurry); brightness: mean grey level 0-255."""
    g = np.asarray(tile_img.convert("L"), dtype=np.float32)
    rgb = np.asarray(tile_img)
    nodata = float((rgb.max(axis=2) <= 2).mean())
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    valid = (rgb.max(axis=2) > 2)[1:-1, 1:-1]
    sharp = float(lap[valid].var()) if valid.mean() > 0.2 else float("nan")
    return dict(nodata_frac=round(nodata, 4), sharpness=round(sharp, 2), brightness=round(float(g.mean()), 1))


def report_quality(Q, R):
    q = Q.merge(R[["region_id", "dataset", "source_image"]], on="region_id")
    print("\nTILE QUALITY (written to tile_quality.parquet)")
    for ds, s in q.groupby("dataset"):
        print(f"  {ds:<6} tiles {len(s):>6} | >50% no-data {int((s.nodata_frac > 0.5).sum()):>5} | "
              f"any no-data {int((s.nodata_frac > 0.01).sum()):>5} | sharpness median {s.sharpness.median():.0f} | "
              f"brightness median {s.brightness.median():.0f}")
    # per image: 75th percentile of tile sharpness (flat water tiles would drag a median to ~0)
    img = q.groupby(["dataset", "source_image"])["sharpness"].quantile(0.75).reset_index()
    # blur outliers are judged within each dataset (sensors differ, so cross-dataset
    # comparisons flag everything): an image is "blurry" if its sharpness is below a
    # quarter of its dataset's median image sharpness.
    for ds, s in img.groupby("dataset"):
        thr = 0.25 * s["sharpness"].median()
        blurry = s[s["sharpness"] < thr].sort_values("sharpness")
        print(f"  {ds:<6} images much blurrier than typical (sharpness < {thr:.0f}): {len(blurry)} of {len(s)}")
        if len(blurry):
            print("    e.g.", ", ".join(blurry["source_image"].head(8)))
    regs = q.groupby("region_id")["nodata_frac"].apply(lambda s: (s > 0.5).mean())
    print(f"  regions where over 10% of tiles are >50% no-data: {int((regs > 0.10).sum())}")
    print("  These are measurements only. The team decides the thresholds (docs/CHANGELOG.md).")


if __name__ == "__main__":
    main()
