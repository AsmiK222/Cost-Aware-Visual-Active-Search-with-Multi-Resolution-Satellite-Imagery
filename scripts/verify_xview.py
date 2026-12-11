"""Check the xView download: image count, labels, image sizes, class ids.

Usage (from the project folder):
    python scripts/verify_xview.py --root D:/xview_kaggle

Writes data/processed/image_sizes.csv (used by feasibility.py).
"""
import argparse
import collections
import csv
import json
import pathlib

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # xView scenes are large; disable PIL's size warning

# Believed original xView type_ids for maritime vessels. VERIFY against the counts printed below.
VESSEL_IDS = [40, 41, 42, 44, 45, 47, 49, 50, 51, 52]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains train_images and train_labels")
    ap.add_argument("--out", default="data/processed/image_sizes.csv")
    args = ap.parse_args()
    root = pathlib.Path(args.root)

    # Images (Kaggle nests them: train_images/train_images/*.tif)
    tifs = sorted(root.glob("train_images/**/*.tif"))
    names = {p.name: p for p in tifs}
    print(f"TIF images found: {len(tifs)}  (official site says 846)")

    # Labels
    gj_paths = list(root.glob("**/xView_train.geojson"))
    if not gj_paths:
        raise SystemExit("xView_train.geojson not found under --root")
    print("Loading labels (372 MB, takes a minute)...")
    feats = json.load(open(gj_paths[0]))["features"]
    print(f"Boxes in labels: {len(feats)}")

    ids = collections.Counter(f["properties"]["image_id"] for f in feats)
    missing = [i for i in ids if i not in names]
    print(f"Images referenced by labels: {len(ids)} | with no image file: {len(missing)}")
    if missing:
        print("  examples:", missing[:10])
    unlabelled = [n for n in names if n not in ids]
    print(f"Images with no labels at all: {len(unlabelled)}")

    # Class ids
    types = collections.Counter(f["properties"]["type_id"] for f in feats)
    print("\nBoxes per type_id:")
    for t, c in sorted(types.items()):
        flag = "  <- vessel (assumed)" if t in VESSEL_IDS else ""
        print(f"  {t:>3}: {c:>7}{flag}")
    n_vessel = sum(types[t] for t in VESSEL_IDS)
    img_vessel = {f["properties"]["image_id"] for f in feats if f["properties"]["type_id"] in VESSEL_IDS}
    print(f"\nVessel boxes: {n_vessel} in {len(img_vessel)} images")

    # Bad boxes
    bad = 0
    for f in feats:
        x0, y0, x1, y1 = map(int, f["properties"]["bounds_imcoords"].split(","))
        if x1 <= x0 or y1 <= y0:
            bad += 1
    print(f"Zero-area boxes: {bad}")

    # Image sizes (reads headers only, fast)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bad_imgs = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "width", "height", "mode"])
        for p in tifs:
            try:
                with Image.open(p) as im:
                    w.writerow([p.name, im.width, im.height, im.mode])
            except Exception as e:  # noqa: BLE001
                bad_imgs += 1
                print("  could not open", p.name, e)
    print(f"\nImage sizes written to {out} | unreadable images: {bad_imgs}")
    print("Done. Paste this output to the team / DATA.md.")


if __name__ == "__main__":
    main()
