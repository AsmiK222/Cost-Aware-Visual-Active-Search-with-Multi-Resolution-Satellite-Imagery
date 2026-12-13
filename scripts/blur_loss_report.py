"""What the v3 blur exclusion costs (answers P2's review of 2026-12-13).

Reports:
  1. NaN count: images where measure B could not estimate sigma, and why
     (no black-free tiles, or signal < 3x noise at coarse scale). NaN never flags B, and v3
     needs A AND B, so a NaN image is always kept.
  2. Ship loss per class: DOTA v1.0 has a single vessel class ("ship"), so the per-class
     table has one row; it is broken down further by ship length (m), the DOTA
     'difficult' flag and imagery source, counting only ships inside canonical regions
     (variant 0), i.e. what the benchmark actually searches.

Usage (from the project folder, after blur_rule.py has written results/stage1/blur_rule.csv):
    python scripts/blur_loss_report.py --dota data/raw/dota
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

LEN_BINS = [0, 10, 20, 50, np.inf]
LEN_LABELS = ["<10 m", "10-20 m", "20-50 m", ">=50 m"]


def parse_label(path, class_name="ship"):
    source, gsd, rows = None, None, []
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        low = s.lower()
        if low.startswith("imagesource:"):
            source = s.split(":", 1)[1].strip() or None
            continue
        if low.startswith("gsd:"):
            try:
                gsd = float(s.split(":", 1)[1])
            except ValueError:
                gsd = None
            continue
        p = s.split()
        if len(p) >= 9 and p[8] == class_name:
            xy = np.array(p[:8], dtype=float).reshape(4, 2)
            sides = np.linalg.norm(xy - np.roll(xy, -1, axis=0), axis=1)
            rows.append(dict(cx=xy[:, 0].mean(), cy=xy[:, 1].mean(), len_px=float(sides.max()),
                             difficult=int(p[9]) if len(p) >= 10 and p[9].isdigit() else 0))
    return source, gsd, rows


def find_label(root, stem):
    for sp in ("train", "val"):
        f = root / sp / "labelTxt" / f"{stem}.txt"
        if f.exists():
            return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dota", default="data/raw/dota")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--blur-csv", default="results/stage1/blur_rule.csv")
    ap.add_argument("--out", default="results/stage1/blur_loss.csv")
    a = ap.parse_args()
    root, P = pathlib.Path(a.dota), pathlib.Path(a.processed)

    B = pd.read_csv(a.blur_csv)
    d = B[B["dataset"] == "dota"].copy()

    # 1. NaN count
    nan = d[d["sigma_px"].isna()]
    no_tiles = nan[nan["snr_coarse"].isna()]
    low_snr = nan[nan["snr_coarse"].notna()]
    print(f"measure B, DOTA: {len(d)} images | sigma estimated {len(d) - len(nan)} | NaN {len(nan)}")
    print(f"  NaN because no black-free tiles: {len(no_tiles)}"
          + (f" ({', '.join(no_tiles.source_image)})" if len(no_tiles) else ""))
    print(f"  NaN because signal < 3x noise at 0.05 cycles/px: {len(low_snr)}"
          + (f" ({', '.join(low_snr.source_image)})" if len(low_snr) else ""))
    if len(nan):
        a_nan = nan[nan["flag_detail"]]
        print(f"  of these, flagged by A (kept, because v3 needs both): {len(a_nan)}"
              + (f" ({', '.join(a_nan.source_image)})" if len(a_nan) else ""))
    xv = B[B["dataset"] == "xview"]
    xv = xv[xv["sigma_px"].notna() | xv["snr_coarse"].notna()]  # the sampled xView check images
    print(f"measure B, xView check sample: {len(xv)} images | NaN {int(xv['sigma_px'].isna().sum())}")

    # 2. ship loss, ships inside canonical regions only
    R = pd.read_parquet(P / "regions.parquet")
    R0 = R[(R["dataset"] == "dota") & (R["variant"] == 0)]
    T = pd.read_parquet(P / "tiles.parquet", columns=["region_id", "px_y0", "px_x0"])
    T = T.merge(R0[["region_id", "source_image", "scale"]], on="region_id")
    tile = 256
    excluded = set(d.loc[d["excluded"], "source_image"])
    rows = []
    for key, g in T.groupby("source_image"):
        lab = find_label(root, key.split("/", 1)[1])
        if lab is None:
            raise SystemExit(f"label file for {key} not found under {root}")
        source, gsd, ships = parse_label(lab)
        scale = float(g["scale"].iloc[0])
        cells = set(zip((g["px_y0"] // tile).astype(int), (g["px_x0"] // tile).astype(int)))
        oy, ox = int(g["px_y0"].min() % tile), int(g["px_x0"].min() % tile)  # 0 for variant 0
        for s in ships:
            y, x = s["cy"] * scale - oy, s["cx"] * scale - ox
            if (int(y // tile), int(x // tile)) not in cells:
                continue
            rows.append(dict(source_image=key, source=source or "unknown", difficult=s["difficult"],
                             length_m=s["len_px"] * gsd if gsd else np.nan, excluded=key in excluded))
    S = pd.DataFrame(rows)
    S["length_bin"] = pd.cut(S["length_m"], LEN_BINS, labels=LEN_LABELS, right=False)

    def table(by):
        t = S.groupby(by, observed=False)["excluded"].agg(total="size", lost="sum")
        t["lost_pct"] = (100 * t["lost"] / t["total"].clip(lower=1)).round(1)
        return t

    print(f"\nships inside canonical DOTA regions: {len(S)} | in excluded images: {int(S.excluded.sum())} "
          f"({S.excluded.mean():.1%})")
    if len(S) != int(R0.merge(pd.read_parquet(P / "tiles.parquet", columns=["region_id", "y_count"]),
                              on="region_id")["y_count"].sum()):
        print("  NOTE: count differs from tiles.parquet y_count total; check the label path / build.")
    print("\nper class (DOTA v1.0 has one vessel class):")
    print(pd.DataFrame({"total": [len(S)], "lost": [int(S.excluded.sum())],
                        "lost_pct": [round(100 * S.excluded.mean(), 1)]}, index=["ship"]).to_string())
    for by, name in (("length_bin", "by ship length (native gsd x longest box side)"),
                     ("difficult", "by DOTA 'difficult' flag"), ("source", "by imagery source")):
        print(f"\n{name}:")
        print(table(by).to_string())
    if S["length_m"].isna().any():
        print(f"\n({int(S['length_m'].isna().sum())} ships without a gsd header are not in any length bin)")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([table(b).reset_index().rename(columns={b: "group"}).assign(breakdown=b)
               for b in ("length_bin", "difficult", "source")]).to_csv(out, index=False)
    S.to_csv(out.with_name("blur_loss_ships.csv"), index=False)
    print(f"\nwritten: {out}, {out.with_name('blur_loss_ships.csv')}")


if __name__ == "__main__":
    main()
