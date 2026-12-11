"""Resolution sanity sheet (Stage 1, week 3): HR, MR and LR side by side for vessel tiles.

Uses plain area (box) downsampling by the tier factors, i.e. the optimistic case before
the week-4 degradation model adds blur and noise. If vessels are already invisible at LR
here, they will be worse after degradation: raise it with the team before M1 freezes the
tier factors.

Writes results/stage1/resolution_sheet_seed<seed>.png. Boxes are drawn on HR only.

Usage (from the project folder):
    python scripts/resolution_sheet.py --xview data/raw/xview
    python scripts/resolution_sheet.py --xview data/raw/xview --factors 4 2   # try other tiers
"""
import argparse
import pathlib

import pandas as pd
from PIL import Image

import tilelib as tl


def tier(tile_img, factor, tile):
    small = tile_img.resize((tile // factor, tile // factor), Image.Resampling.BOX)
    return small.resize((tile, tile), Image.Resampling.NEAREST)  # enlarge for viewing only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", required=True)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--vessel-ids", default="40,41,42,44,45,47,49,50,51,52")
    ap.add_argument("--per-dataset", type=int, default=6)
    ap.add_argument("--factors", type=int, nargs=2, default=[4, 8], metavar=("MR", "LR"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    R = pd.read_parquet(P / "regions.parquet")
    T = pd.read_parquet(P / "tiles.parquet")
    I = pd.read_parquet(P / "images.parquet")
    R = R[R["variant"] == 0]
    T = T.merge(R[["region_id", "dataset", "source_image", "image_file", "scale", "gsd_effective"]], on="region_id")
    T = T[T["y_present"] == 1]

    # half single-vessel tiles (usually small boats), half multi-vessel tiles
    pick = []
    for ds, sub in T.groupby("dataset"):
        n1 = a.per_dataset // 2
        single, multi = sub[sub["y_count"] == 1], sub[sub["y_count"] > 1]
        pick.append(single.sample(min(n1, len(single)), random_state=a.seed))
        pick.append(multi.sample(min(a.per_dataset - n1, len(multi)), random_state=a.seed))
    pick = pd.concat(pick)
    vids = {int(x) for x in a.vessel_ids.split(",")}
    boxes = tl.boxes_for_images(I[I["source_image"].isin(pick["source_image"])], a.xview, vids)

    mr, lr = a.factors
    cards = []
    for img_key, g in pick.groupby("source_image", sort=False):
        img = tl.open_rgb(g["image_file"].iloc[0])
        for _, t in g.iterrows():
            hr = tl.crop_tile(img, t["px_y0"], t["px_x0"], t["scale"], a.tile)
            gsd = t["gsd_effective"]
            panels = [tier(hr, mr, a.tile), tier(hr, lr, a.tile)]
            hr_drawn = tl.draw_boxes(hr.copy(), boxes.get(img_key, []), t["px_y0"], t["px_x0"], t["scale"])
            strip = [tl.label_strip(hr_drawn, f"HR {gsd:.2f} m  ({t['dataset']}, {t['y_count']} vessel)", h=18),
                     tl.label_strip(panels[0], f"MR {gsd * mr:.2f} m  (x{mr})", h=18),
                     tl.label_strip(panels[1], f"LR {gsd * lr:.2f} m  (x{lr})", h=18)]
            cards.append(tl.grid(strip, cols=3, pad=2, bg=(255, 255, 255)))
    sheet = tl.grid(cards, cols=2, pad=10)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"resolution_sheet_x{mr}x{lr}_seed{a.seed}.png"
    sheet.save(f)
    print(f"{len(cards)} tiles -> {f}")
    print("Question for the team: at LR, can you still tell which tiles hold a vessel?")


if __name__ == "__main__":
    main()
