"""20-tile label spot check (Stage 1, week 3), per dataset.

For each dataset, samples N positive and N negative canonical tiles (fixed seed), crops
them from the source image, draws the raw vessel boxes (red) and their centres (yellow),
and recomputes the label from the raw boxes. Writes:
    results/stage1/spot_check_<dataset>_seed<seed>.png   sheet to inspect by eye
    results/stage1/spot_check_<dataset>_seed<seed>.csv   stored vs recomputed labels

What to look for on the sheet:
  * POS tiles: at least one yellow centre dot lies inside the tile.
  * NEG tiles: no yellow centre dot inside the tile (box edges from neighbours are fine).
  * Boxes sit on actual ships. If boxes are shifted or mirrored, there is a coordinate bug.
Any mismatch or wrong-looking box blocks the handoff: fix, rebuild, rerun with a new --seed.

Usage (from the project folder):
    python scripts/spot_check.py --xview data/raw/xview
    python scripts/spot_check.py --xview data/raw/xview --seed 2     # a fresh sample
"""
import argparse
import pathlib

import pandas as pd

import tilelib as tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", required=True, help="xView root (for the geojson)")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--vessel-ids", default="40,41,42,44,45,47,49,50,51,52")
    ap.add_argument("--n", type=int, default=10, help="positives and negatives per dataset")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    R = pd.read_parquet(P / "regions.parquet")
    T = pd.read_parquet(P / "tiles.parquet")
    I = pd.read_parquet(P / "images.parquet")
    R = R[R["variant"] == 0]
    T = T.merge(R[["region_id", "dataset", "source_image", "image_file", "scale"]], on="region_id")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = {int(x) for x in a.vessel_ids.split(",")}

    any_bad = False
    for ds in sorted(T["dataset"].unique()):
        sub = T[T["dataset"] == ds]
        pos = sub[sub["y_present"] == 1].sample(min(a.n, (sub["y_present"] == 1).sum()), random_state=a.seed)
        neg = sub[sub["y_present"] == 0].sample(min(a.n, (sub["y_present"] == 0).sum()), random_state=a.seed)
        pick = pd.concat([pos, neg])
        boxes = tl.boxes_for_images(I[I["source_image"].isin(pick["source_image"])], a.xview, vids)

        cards, rows = [], []
        for img_key, g in pick.groupby("source_image", sort=False):
            img = tl.open_rgb(g["image_file"].iloc[0])
            for _, t in g.iterrows():
                tile = tl.crop_tile(img, t["px_y0"], t["px_x0"], t["scale"], a.tile)
                polys = boxes.get(img_key, [])
                k = tl.centres_in_tile(polys, t["px_y0"], t["px_x0"], t["scale"], a.tile)
                ok = (k == t["y_count"]) and ((k > 0) == bool(t["y_present"]))
                any_bad |= not ok
                tl.draw_boxes(tile, polys, t["px_y0"], t["px_x0"], t["scale"])
                tag = "POS" if t["y_present"] else "NEG"
                text = (f"{tag} stored={t['y_count']} raw={k} {'OK' if ok else 'MISMATCH'}\n"
                        f"{t['region_id'][-24:]} t{t['tile_id']}")
                cards.append(tl.label_strip(tile, text, bg=(255, 255, 255) if ok else (255, 200, 200)))
                rows.append(dict(dataset=ds, region_id=t["region_id"], tile_id=t["tile_id"],
                                 y_present=t["y_present"], y_count=t["y_count"], raw_count=k, match=ok))
        sheet = tl.grid(cards, cols=5)
        png = out / f"spot_check_{ds}_seed{a.seed}.png"
        sheet.save(png)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"spot_check_{ds}_seed{a.seed}.csv", index=False)
        print(f"{ds:<6} {len(df)} tiles | label mismatches: {(~df['match']).sum()} | sheet: {png}")

    print("\nRESULT:", "FAIL, fix before handoff" if any_bad else
          "labels match raw boxes. Now open the sheets and check the boxes sit on ships.")


if __name__ == "__main__":
    main()
