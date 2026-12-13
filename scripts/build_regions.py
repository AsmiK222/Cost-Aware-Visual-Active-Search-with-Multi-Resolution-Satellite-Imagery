"""Build regions.parquet, tiles.parquet and images.parquet (Stage 1, week 3).

Usage (from the project folder):
  python scripts/build_regions.py --xview data/raw/xview --dota data/raw/dota --offsets 4

Columns added by the 2026-12-09 decisions:
  regions: dataset, source, gsd_native, gsd_effective, scale, variant, strict, fold, split
  fold   : 0-4, by source image, stratified by dataset. All variants of an image share its fold.
  split  : default view (test = fold 0, val = fold 1, train = rest). Rotate with --test-fold.
  variant: 0 = canonical region (evaluation); >0 = shifted grid, for training augmentation only.
"""
import argparse
import json
import pathlib

import pandas as pd

import regionlib as rl

OFFSETS = {1: [(0, 0)], 4: [(0, 0), (0, 128), (128, 0), (128, 128)]}


def load_exclusions(path):
    """Image keys from every list in the YAML (e.g. {dota_blur: [dota/P1427, ...]})."""
    import yaml
    p = pathlib.Path(path)
    if not p.exists():
        return set()
    data = yaml.safe_load(p.read_text()) or {}
    keys = set()
    for v in data.values():
        if isinstance(v, list):
            keys.update(str(x) for x in v)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", required=True)
    ap.add_argument("--dota", default=None)
    ap.add_argument("--sizes", default="data/processed/image_sizes.csv")
    ap.add_argument("--vessel-ids", default="40,41,42,44,45,47,49,50,51,52")
    ap.add_argument("--rule", choices=["relaxed", "strict"], default="relaxed")
    ap.add_argument("--gsd-max", type=float, default=0.5)
    ap.add_argument("--mode", choices=["native", "down_to"], default="native")
    ap.add_argument("--offsets", type=int, choices=[1, 4], default=1)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--test-fold", type=int, default=0)
    ap.add_argument("--design", choices=["dota_heldout", "pooled"], default="dota_heldout",
                    help="dota_heldout (S2): DOTA is a cross-dataset test only, never trained on. "
                         "pooled (S3): DOTA shares the xView folds.")
    ap.add_argument("--exclude", default="configs/exclusions.yaml",
                    help="YAML of image keys to drop (e.g. the blur rule output); ignored if missing")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()

    vids = {int(x) for x in a.vessel_ids.split(",")}
    images, _ = rl.load_xview(a.xview, vids, a.sizes)
    if a.dota:
        images += rl.load_dota(a.dota)[0]

    excluded = load_exclusions(a.exclude)
    # With DOTA held out, excluded DOTA images stay in the build as split
    # 'test_crossdata_excluded' (sensitivity analysis). Any other exclusion drops the image.
    keep_as_sensitivity = {k for k in excluded if k.startswith("dota/")} if a.design == "dota_heldout" else set()
    kept, dropped = rl.resolve_gsd(images, gsd_max=a.gsd_max, mode=a.mode, exclude=excluded - keep_as_sensitivity)
    rule = rl.RELAXED if a.rule == "relaxed" else rl.STRICT
    regs, tiles = rl.build_regions(kept, tile=a.tile, grid=a.grid, rule=rule, offsets=OFFSETS[a.offsets])
    # every kept xView image gets a fold (scorer training may use images without regions)
    xview_keys = [im.key for im, _, _ in kept if im.dataset == "xview"]
    fold_of = rl.assign_folds_all(regs, xview_keys, k=a.folds, seed=a.seed)
    geom = rl.geometry_id(tile=a.tile, grid=a.grid, rule=a.rule, gsd_max=a.gsd_max, mode=a.mode,
                          offsets=a.offsets, vessel_ids=sorted(vids), partial_min=rl.PARTIAL_MIN)

    R = pd.DataFrame(regs)
    if R.empty:
        raise SystemExit("No regions qualified. Check paths, vessel ids and rules.")
    R["fold"] = R["source_image"].map(fold_of).astype(int)
    R["split"] = [rl.split_for(f, a.test_fold, a.folds) for f in R["fold"]]
    R["excluded"] = R["source_image"].isin(excluded)
    if a.design == "dota_heldout":
        # S2: DOTA is never used for training, validation or tuning; folds rotate over xView only.
        R.loc[R["dataset"] == "dota", "split"] = "test_crossdata"
        R.loc[(R["dataset"] == "dota") & R["excluded"], "split"] = "test_crossdata_excluded"
    T = pd.DataFrame(tiles)

    kept_keys = {im.key for im, _, _ in kept}
    I = pd.DataFrame([dict(source_image=im.key, dataset=im.dataset, file=im.file, source=im.source or "unknown",
                           gsd=im.gsd, height=im.height, width=im.width, n_targets=len(im.centres),
                           kept=im.key in kept_keys, excluded=im.key in excluded,
                           fold=fold_of.get(im.key)) for im in images])

    # integrity checks
    assert R.groupby("source_image")["fold"].nunique().max() == 1, "an image is in two folds"
    assert (R["fold"] == R["source_image"].map(I.set_index("source_image")["fold"])).all(), "region fold != image fold"
    assert R["region_id"].is_unique, "duplicate region ids"
    pos = T.groupby("region_id")["y_present"].sum()
    assert (pos.reindex(R["region_id"]).to_numpy() == R["n_target_tiles"].to_numpy()).all(), "tile labels disagree"

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R.to_parquet(out / "regions.parquet", index=False)
    T.to_parquet(out / "tiles.parquet", index=False)
    I.to_parquet(out / "images.parquet", index=False)

    canon = R[R["variant"] == 0]
    summary = {
        "geometry_id": geom,
        "excluded_images": sorted(excluded),
        "settings": vars(a),
        "dropped_by_gsd_policy": dropped,
        "canonical_regions": int(len(canon)),
        "augmentation_variants": int((R["variant"] > 0).sum()),
        "strict_subset_regions": int(canon["strict"].sum()),
        "xview_images_with_fold": int(I[(I["dataset"] == "xview") & I["fold"].notna()].shape[0]),
        "tiles_with_fragment": int(T["y_partial"].sum()),
        "negative_tiles_with_fragment": int(((T["y_present"] == 0) & (T["y_partial"] == 1)).sum()),
        "per_fold": {int(f): {"images": int(g["source_image"].nunique()), "regions": int(len(g)),
                              "by_dataset": g.groupby("dataset")["source_image"].nunique().to_dict()}
                     for f, g in canon.groupby("fold")},
    }
    (out / "regions_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"canonical regions: {len(canon)}  | augmentation variants: {summary['augmentation_variants']}"
          f"  | strict subset: {summary['strict_subset_regions']}")
    print(f"design: {a.design} | mode: {a.mode} | geometry_id: {geom} | excluded images: {len(excluded)}")
    print(f"xView images with a fold: {summary['xview_images_with_fold']} | "
          f"negative tiles holding a fragment (y_partial): {summary['negative_tiles_with_fragment']}")
    print(canon.groupby(["split", "dataset"])["source_image"].nunique().unstack(fill_value=0).to_string())
    print(f"written: {out / 'regions.parquet'}, tiles.parquet, images.parquet, regions_summary.json")


if __name__ == "__main__":
    main()
