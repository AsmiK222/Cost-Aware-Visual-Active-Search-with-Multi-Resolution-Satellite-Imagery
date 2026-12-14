"""Week 5 reproduction check: random search ANT on xView small car, as in the WACV 2024
visual active search paper (Sarkar et al., Table 1, N = 30, C = 25 / 50 / 75).

What is reproduced (from the paper and the released code, github.com/anindyasarkarIITH/VAS):
  - Target: xView type_id 18 (Small Car). A grid cell is a target cell if a small-car box lies in it.
  - Grid, "code" (default): Prepare_data.py resizes each image for the network but assigns
    labels with the ORIGINAL box coordinates (it never rescales them) on 500 px chips of a
    6 x 5 grid, so labels cover original pixels [0, 3000) x [0, 2500). A box belongs to a chip
    if one of its x edges lies strictly inside the chip's column and one of its y edges strictly
    inside its row (wv_util.chip_image). Images without any target cell are dropped.
  - Grid, "crop": the paper's text instead describes a random 2,500 x 3,000 crop, 500 px cells.
  - Query cost: Manhattan distance between consecutive cells (the paper's main setting).
    The first query is free (as in vas_test.py; the paper's "dummy start cell" is not
    specified further; --start corner / centre are alternatives). An episode ends when the
    next query would take the total over C; that query is not made.
  - Random search: each query picks uniformly among unexplored cells.
  - ANT: target cells found per image, averaged over images.
The paper's 67 / 33 train/test split is random and unpublished. Random search needs no
training, so ANT is reported over all eligible images, and the spread over 200 random 33 %
"test" subsets is reported as well.

Usage (from the project folder):
    python scripts/repro_vas_random.py --xview data/raw/xview
    python scripts/repro_vas_random.py --xview data/raw/xview --grid crop
    python scripts/repro_vas_random.py --xview data/raw/xview --start corner
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

SMALL_CAR = 18
CHIP = 500
H, W = 5, 6                    # rows x columns, N = 30
BUDGETS = (25, 50, 75)
PUBLISHED = {"random": {25: 3.41, 50: 3.95, 75: 4.52}, "VAS": {25: 4.61, 50: 7.49, 75: 9.88}}


def load_boxes(root):
    root = pathlib.Path(root)
    files = sorted(p.name for p in root.glob("train_images/**/*.tif"))
    gj = next(root.glob("**/xView_train.geojson"))
    boxes = {f: [] for f in files}
    for f in json.load(open(gj))["features"]:
        p = f["properties"]
        if p.get("type_id") != SMALL_CAR or not p.get("bounds_imcoords") or p["image_id"] not in boxes:
            continue
        v = [int(x) for x in p["bounds_imcoords"].split(",")]
        if len(v) == 4:
            boxes[p["image_id"]].append(v)
    return {k: np.array(v, float).reshape(-1, 4) for k, v in boxes.items()}


def cell_labels(b, x_off=0.0, y_off=0.0):
    """wv_util.chip_image rule on a W x H grid of CHIP px starting at (x_off, y_off)."""
    lab = np.zeros((H, W), int)
    if len(b) == 0:
        return lab
    x0, y0, x1, y1 = (b[:, 0] - x_off, b[:, 1] - y_off, b[:, 2] - x_off, b[:, 3] - y_off)
    for i in range(W):
        lo, hi = i * CHIP, (i + 1) * CHIP
        inx = ((x0 > lo) & (x0 < hi)) | ((x1 > lo) & (x1 < hi))
        for j in range(H):
            lo2, hi2 = j * CHIP, (j + 1) * CHIP
            iny = ((y0 > lo2) & (y0 < hi2)) | ((y1 > lo2) & (y1 < hi2))
            lab[j, i] = int(np.any(inx & iny))
    return lab


def random_search(lab, C, rng, start, reps):
    """Returns (mean targets found, mean queries) over reps random episodes."""
    flat = lab.ravel()
    rr, cc = np.divmod(np.arange(flat.size), W)
    found = queries = 0
    for _ in range(reps):
        spent = 0
        pr, pc = start
        for k in rng.permutation(flat.size):
            d = 0 if pr is None else abs(rr[k] - pr) + abs(cc[k] - pc)
            if spent + d > C:
                break
            spent += d
            pr, pc = rr[k], cc[k]
            queries += 1
            found += flat[k]
    return found / reps, queries / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", default="data/raw/xview")
    ap.add_argument("--grid", choices=["code", "crop"], default="code")
    ap.add_argument("--start", choices=["free", "corner", "centre"], default="free")
    ap.add_argument("--reps", type=int, default=200, help="random episodes per image and budget")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage1/repro_vas")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    start = {"free": (None, None), "corner": (0, 0), "centre": (H // 2, W // 2)}[a.start]

    print("loading small-car boxes from the xView geojson ...")
    boxes = load_boxes(a.xview)
    rows = []
    if a.grid == "crop":
        import regionlib as rl
    for name, b in boxes.items():
        if a.grid == "code":
            lab = cell_labels(b)
        else:
            path = next(pathlib.Path(a.xview).glob(f"train_images/**/{name}"))
            h, w = rl._image_size(path)
            if h < H * CHIP or w < W * CHIP:
                continue
            lab = cell_labels(b, rng.integers(0, w - W * CHIP + 1), rng.integers(0, h - H * CHIP + 1))
        if lab.sum() == 0:
            continue
        r = {"image": name, "target_cells": int(lab.sum())}
        for C in BUDGETS:
            r[f"ant_C{C}"], r[f"queries_C{C}"] = random_search(lab, C, rng, start, a.reps)
        rows.append(r)
    D = pd.DataFrame(rows)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.grid}_{a.start}"
    D.to_csv(out / f"random_ant_{tag}.csv", index=False)

    n = len(D)
    print(f"\ngrid: {a.grid} | first query: {a.start} | images with >= 1 small-car cell: {n} of {len(boxes)}")
    print(f"target cells per image: mean {D.target_cells.mean():.2f}, median {D.target_cells.median():.0f} (of 30)")
    boot = np.random.default_rng(1)
    idx = boot.integers(0, n, (2000, n))
    sub = [boot.choice(n, max(1, round(n / 3)), replace=False) for _ in range(200)]
    summary = []
    print(f"\n{'C':>3} | {'queries':>7} | {'ANT (all)':>9} | {'95% CI':>13} | {'33% subsets':>15} | {'paper':>5} | {'diff':>6}")
    for C in BUDGETS:
        v = D[f"ant_C{C}"].to_numpy()
        ci = np.quantile(v[idx].mean(1), [0.025, 0.975])
        s = np.array([v[i].mean() for i in sub])
        p = PUBLISHED["random"][C]
        summary.append(dict(C=C, queries=D[f"queries_C{C}"].mean(), ant=v.mean(), ci_lo=ci[0], ci_hi=ci[1],
                            subset_lo=np.quantile(s, 0.025), subset_hi=np.quantile(s, 0.975), paper=p))
        print(f"{C:>3} | {D[f'queries_C{C}'].mean():7.2f} | {v.mean():9.2f} | {ci[0]:5.2f} to {ci[1]:5.2f} | "
              f"{np.quantile(s, .025):5.2f} to {np.quantile(s, .975):5.2f} | {p:5.2f} | {v.mean() - p:+6.2f}")
    S = pd.DataFrame(summary)
    S.to_csv(out / f"summary_{tag}.csv", index=False)

    q = S.set_index("C")["queries"]
    print(f"\nconsistency check (needs no data): random search finds about target_cells x queries / 30, so")
    print(f"  ANT(75) / ANT(25) should be close to queries(75) / queries(25) = {q[75] / q[25]:.2f}.")
    print(f"  ours: {S.ant.iloc[2] / S.ant.iloc[0]:.2f} | paper's random search: {4.52 / 3.41:.2f}")
    print(f"written: {out / f'random_ant_{tag}.csv'}, {out / f'summary_{tag}.csv'}")


if __name__ == "__main__":
    main()
