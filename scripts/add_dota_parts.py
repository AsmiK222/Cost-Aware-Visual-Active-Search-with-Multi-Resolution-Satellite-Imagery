"""Find DOTA image zips, work out whether each is train / val / test, and extract
the PNGs straight into data/raw/dota/{train,val}/images. Test parts are skipped.

Usage (from the project folder):
    python scripts/add_dota_parts.py                  # looks in D:/Downloads and data/raw
    python scripts/add_dota_parts.py --delete         # also deletes each zip after a full extract
    python scripts/add_dota_parts.py --search E:/somewhere
"""
import argparse
import pathlib
import shutil
import zipfile

DOTA = pathlib.Path("data/raw/dota")


def label_stems(split):
    return {p.stem for p in (DOTA / split / "labelTxt").glob("*.txt")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", nargs="*", default=["D:/Downloads", "data/raw"])
    ap.add_argument("--delete", action="store_true", help="delete a zip after all its PNGs are in place")
    a = ap.parse_args()

    labels = {s: label_stems(s) for s in ("train", "val")}
    if not labels["train"] or not labels["val"]:
        raise SystemExit("Labels missing: expected data/raw/dota/train/labelTxt and val/labelTxt with .txt files.")

    zips = []
    for d in a.search:
        p = pathlib.Path(d)
        if p.exists():
            zips += sorted(p.glob("*.zip"))
    if not zips:
        print("No .zip files found in:", ", ".join(a.search))
        print("Download the remaining parts first (train/images part1, part3; val/images part1).")

    for zp in zips:
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print(f"[skip] {zp} is not a valid zip (incomplete download?)")
            continue
        with zf:
            pngs = [i for i in zf.infolist() if i.filename.lower().endswith(".png") and not i.is_dir()]
            if not pngs:
                continue  # not a DOTA image zip
            stems = {pathlib.PurePosixPath(i.filename).stem for i in pngs}
            n_tr, n_va = len(stems & labels["train"]), len(stems & labels["val"])
            if n_tr == 0 and n_va == 0:
                print(f"[test?] {zp.name}: {len(pngs)} PNGs, none match train or val labels -> skipped (test part)")
                continue
            split = "train" if n_tr >= n_va else "val"
            out = DOTA / split / "images"
            out.mkdir(parents=True, exist_ok=True)
            added = skipped = 0
            for info in pngs:
                stem = pathlib.PurePosixPath(info.filename).stem
                if stem not in labels[split]:
                    continue
                dst = out / f"{stem}.png"
                if dst.exists() and dst.stat().st_size == info.file_size:
                    skipped += 1
                    continue
                with zf.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                added += 1
            print(f"[{split}] {zp.name}: {len(pngs)} PNGs -> added {added}, already present {skipped}")
        if a.delete and added + skipped == len(pngs):
            zp.unlink()
            print(f"        deleted {zp.name}")

    for s in ("train", "val"):
        imgs = {p.stem for p in (DOTA / s / "images").glob("*.png")}
        print(f"{s:<5}: images {len(imgs):>5} / labels {len(labels[s]):>5} | still missing {len(labels[s] - imgs)}")


if __name__ == "__main__":
    main()
