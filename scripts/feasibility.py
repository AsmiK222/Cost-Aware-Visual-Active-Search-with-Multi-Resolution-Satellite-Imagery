"""Region-count feasibility for xView vessels, optionally with DOTA ships (v2).

Counts only (labels + image headers, no pixels). Prints:
  1. a grid of configurations (rules x GSD limit x resolution mode),
  2. the four evaluation designs for the default configuration,
  3. DOTA source metadata, to judge whether hold-out-by-source is possible,
  4. the CV trigger decision (fixed rule: fewer than 25 test source images -> 5-fold CV).

Usage (from the project folder):
  python scripts/feasibility.py --xview data/raw/xview
  python scripts/feasibility.py --xview data/raw/xview --dota data/raw/dota
"""
import argparse
from collections import Counter, defaultdict

import numpy as np

import regionlib as rl

CV_TRIGGER = 25  # fixed in docs/CHANGELOG.md; do not change after seeing results


EXCLUDE = set()


def run(images, rule, gsd_max, mode, tile=256, grid=12):
    kept, dropped = rl.resolve_gsd(images, gsd_max=gsd_max, mode=mode, exclude=EXCLUDE)
    regs, _ = rl.build_regions(kept, tile=tile, grid=grid, rule=rule)
    folds = rl.assign_folds(regs)
    return kept, dropped, regs, folds


def imgs(regs, ds=None, fold=None, folds=None, strict_only=False):
    return {r["source_image"] for r in regs
            if r["variant"] == 0 and (ds is None or r["dataset"] == ds)
            and (fold is None or folds[r["source_image"]] == fold)
            and (not strict_only or r["strict"])}


def nreg(regs, ds=None, strict_only=False):
    return sum(1 for r in regs if r["variant"] == 0 and (ds is None or r["dataset"] == ds)
               and (not strict_only or r["strict"]))


def trig(n):
    return "5-fold CV" if n < CV_TRIGGER else "single test fold OK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", required=True)
    ap.add_argument("--dota", default=None)
    ap.add_argument("--sizes", default="data/processed/image_sizes.csv")
    ap.add_argument("--vessel-ids", default="40,41,42,44,45,47,49,50,51,52")
    ap.add_argument("--gsd-max", type=float, default=0.5, help="default DOTA GSD limit (m)")
    ap.add_argument("--mode", choices=["native", "down_to"], default="native",
                    help="resolution mode for sections 2-4 (down_to = common 0.3 m HR grid)")
    ap.add_argument("--exclude", default="configs/exclusions.yaml")
    a = ap.parse_args()

    from build_regions import load_exclusions
    EXCLUDE.update(load_exclusions(a.exclude))
    if EXCLUDE:
        print(f"excluding {len(EXCLUDE)} images listed in {a.exclude}")
    vids = {int(x) for x in a.vessel_ids.split(",")}
    xv, xmeta = rl.load_xview(a.xview, vids, a.sizes)
    images = list(xv)
    print(f"xView: {xmeta['images']} images, {sum(len(i.centres) for i in xv)} vessel centres in "
          f"{sum(len(i.centres) > 0 for i in xv)} images | zero-area dropped {xmeta['zero_area_boxes_dropped']}"
          f" | label ids without image {xmeta['label_ids_without_image']}")
    if a.dota:
        dt, dmeta = rl.load_dota(a.dota)
        images += dt
        with_ship = [i for i in dt if len(i.centres)]
        print(f"DOTA:  {dmeta.get('images', 0)} images, {sum(len(i.centres) for i in dt)} ship centres in "
              f"{len(with_ship)} images | missing gsd {dmeta.get('missing_gsd', 0)}"
              f" | missing source {dmeta.get('missing_source', 0)}"
              f" | labels without image {dmeta.get('label_without_image', 0)}")
    has_dota = a.dota is not None

    # ------------------------------------------------------------ 1. config grid
    print("\n1. CONFIGURATIONS  (canonical regions only; 'test imgs' = source images in fold 0)")
    hdr = f"{'rule':<14}{'DOTA gsd<=':>10}{'mode':>9} | {'xView img/reg':>14} {'DOTA img/reg':>13} | {'test imgs xV/DOTA':>18}"
    print(hdr + "\n" + "-" * len(hdr))
    configs = [(n, r) for n, r in (("strict 5/30%", rl.STRICT), ("relaxed 3/40%", rl.RELAXED))]
    gsd_list = [0.4, 0.5, 0.8] if has_dota else [None]
    modes = ["native", "down_to"] if has_dota else ["native"]
    for rname, rule in configs:
        for g in gsd_list:
            for m in modes:
                if m == "down_to" and g != a.gsd_max:
                    continue
                _, _, regs, folds = run(images, rule, g or 1.0, m)
                xi, di = imgs(regs, "xview"), imgs(regs, "dota")
                t_x, t_d = imgs(regs, "xview", 0, folds), imgs(regs, "dota", 0, folds)
                print(f"{rname:<14}{(g if g else '-'):>10}{m:>9} | {len(xi):>5}/{nreg(regs, 'xview'):<8}"
                      f" {len(di):>5}/{nreg(regs, 'dota'):<7} | {len(t_x):>8}/{len(t_d):<9}")

    # ------------------------------------------------------------ 2. designs, default config
    kept, dropped, regs, folds = run(images, rl.RELAXED, a.gsd_max, a.mode)
    print(f"\n2. EVALUATION DESIGNS  (relaxed 3/40%, DOTA gsd <= {a.gsd_max} m, mode {a.mode})")
    if dropped:
        print(f"   DOTA images dropped by GSD policy: {dropped}")
    xi, di = imgs(regs, "xview"), imgs(regs, "dota")
    t_x = imgs(regs, "xview", 0, folds)
    print(f"   S1 xView only, fold-0 test:             {len(t_x):>4} test images -> {trig(len(t_x))}")
    if has_dota:
        print(f"   S2 train xView, test on all DOTA:       {len(di):>4} test images (cross-dataset) -> {trig(len(di))}"
              f"   [in-distribution xView test still {len(t_x)} -> {trig(len(t_x))}]")
        t_all = imgs(regs, None, 0, folds)
        t_d = imgs(regs, "dota", 0, folds)
        print(f"   S3 pooled, stratified fold-0 test:      {len(t_all):>4} test images ({len(t_x)} xView, {len(t_d)} DOTA)"
              f" -> {trig(len(t_all))}")
        # S4: hold out one DOTA source
        src_imgs = defaultdict(set)
        src_regs = Counter()
        for r in regs:
            if r["dataset"] == "dota" and r["variant"] == 0:
                src_imgs[r["source"]].add(r["source_image"])
                src_regs[r["source"]] += 1
        print("   S4 hold out one DOTA source (train on xView + other sources):")
        if not src_imgs:
            print("      no DOTA regions")
        for s, ims in sorted(src_imgs.items(), key=lambda t: -len(t[1])):
            print(f"      {s:<20} {len(ims):>4} images, {src_regs[s]:>4} regions -> {trig(len(ims))}")
    print(f"   Strict-rule subset (always reported too): {nreg(regs, strict_only=True)} regions in "
          f"{len(imgs(regs, strict_only=True))} images")

    # ------------------------------------------------------------ 3. DOTA metadata
    if has_dota:
        print("\n3. DOTA SOURCE METADATA  (all DOTA images that contain ships)")
        ship = [i for i in images if i.dataset == "dota" and len(i.centres)]
        srcs = Counter(i.source or "unknown" for i in ship)
        for s, c in srcs.most_common():
            g = np.array([i.gsd for i in ship if (i.source or "unknown") == s and i.gsd is not None])
            gs = (f"gsd median {np.median(g):.2f} m, range {g.min():.2f}-{g.max():.2f}" if len(g) else "no gsd")
            print(f"   {s:<20} {c:>4} images  ({sum(1 for i in ship if (i.source or 'unknown') == s and i.gsd is None)}"
                  f" missing gsd)  {gs}")
        gfoot = sorted(r["tile_ground_m"] for r in regs if r["dataset"] == "dota" and r["variant"] == 0)
        if gfoot:
            print(f"   Tile ground footprint, DOTA regions ({a.mode}): median {np.median(gfoot):.0f} m,"
                  f" range {gfoot[0]:.0f}-{gfoot[-1]:.0f} m   (xView: {256 * rl.XVIEW_GSD:.0f} m)")
        print("   Hold-out-by-source is only trustworthy if 'unknown' is small and sources look consistent.")

    # ------------------------------------------------------------ 4. folds check
    print("\n4. FOLD BALANCE (default config)")
    for f in range(5):
        fi = imgs(regs, None, f, folds)
        fr = sum(1 for r in regs if r["variant"] == 0 and folds[r["source_image"]] == f)
        per = Counter(k.split("/", 1)[0] for k in fi)
        print(f"   fold {f}: {len(fi):>4} images, {fr:>4} regions  {dict(per)}")
    print(f"\nCV trigger (fixed): fewer than {CV_TRIGGER} source images in the primary test set -> rotate the test fold over all 5 folds.")


if __name__ == "__main__":
    main()
