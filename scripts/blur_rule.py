"""Objective blur rule for the DOTA cross-dataset test (CHANGELOG 2026-12-13 (f)).

RULE v3 (both measures must agree; decided from HR pixels only, before any DOTA model result):
  A. Detail score (v2): hf_ratio per tile = spectral power at 0.25-0.5 cycles/px divided by
     power at 0.05-0.25 cycles/px; image score = 90th percentile over its tiles (tiles at
     most 20 % black). Flag A if the score is below 0.25 x the median DOTA image score.
  B. Enlargement estimate (content-independent): average the power spectrum over the
     image's tiles that contain no black no-data pixels and fit
        P(f) = S f^-alpha exp(-4 pi^2 sigma^2 f^2) + N
     (any scene's power law x Gaussian blur of width sigma px, plus flat noise). S and N are
     solved exactly, so brightness, contrast, texture and noise level drop out. Implied
     enlargement k = sigma / 0.5. Flag B if k >= 2.0 (sigma >= 1.0 px), i.e. the true
     resolution is at least twice as coarse as the 0.3 m pixels. If the image has no
     structure even at coarse scales (signal < 3x noise at 0.05 cycles/px), sigma cannot be
     judged and B is not flagged.
     Validated on synthetic scenes: crisp textured, smooth, JPEG, marina and camera-blurred
     images fit sigma <= 0.7; 3x and 4x enlargement fit 1.25 to 2.0; 2x fits 0.8 to 0.9 (not
     flagged), so the rule catches about 2.5x enlargement or more. Enlargement followed by
     heavy JPEG and noise can hide it (missed, never wrongly flagged).
  Excluded = A and B. Excluded DOTA regions are kept as split 'test_crossdata_excluded' so
  results on all images can be reported as a sensitivity analysis.

Versions 1 and 2 are kept for comparison (--rule v1 / v2), see CHANGELOG (d) and (e).

Usage (from the project folder):
    python scripts/blur_rule.py                 # report only (also writes CSV and spectrum plot)
    python scripts/blur_rule.py --write         # also write configs/exclusions.yaml
"""
import argparse
import datetime
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tilelib as tl  # noqa: E402

TILE_Q = 0.90
REF_Q = 0.01
WITHIN_FACTOR = 0.25
K_MIN = 2.0
MAX_BLACK = 0.20


def image_spectra(P, q, keys):
    """Mean radial log-PSD per image, read from the exported HR tiles."""
    out = {}
    for k in keys:
        rows = q[(q["source_image"] == k) & (q["frac_black"] <= 0.001)]  # spectra: no black at all
        psds = [tl.radial_psd(Image.open(P / "tiles_hr" / r.region_id / f"{r.tile_id}.png"))
                for r in rows.itertuples()]
        psds = [p for p in psds if np.isfinite(p).any()]
        if psds:
            out[k] = np.nanmean(psds, axis=0)
    return out


def plot_spectra(spectra, img, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no spectrum plot")
        return
    keys = [k for k in img["source_image"] if k in spectra]
    if not keys:
        return
    cols = 4
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows), squeeze=False)
    f = tl.PSD_F
    for ax, k in zip(axes.ravel(), keys):
        r = img[img["source_image"] == k].iloc[0]
        y = spectra[k]
        ax.loglog(f, y, lw=1.4, label="image spectrum")
        for sg, style, lab in ((0.5, ":", "sharp (sigma 0.5)"), (1.0, "--", "threshold (sigma 1.0)")):
            m = f ** -r["alpha"] * np.exp(-4 * np.pi ** 2 * sg ** 2 * f ** 2)
            ax.loglog(f, m * y[2] / m[2], style, lw=1, label=lab)
        tag = "EXCLUDED" if r["excluded"] else ("A only" if r["flag_detail"] else ("B only" if r["flag_enlarged"] else "kept"))
        ax.set_title(f"{k.split('/')[1]}  k={r['k_est']:.2f}  {tag}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Image power spectrum vs. sharp and threshold blur curves (same scene slope; Nyquist = 0.5)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"spectrum plot: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--rule", choices=["v3", "v2", "v1"], default="v3")
    ap.add_argument("--check-xview", type=int, default=20,
                    help="also estimate k on this many xView images as a sanity check (0 = skip)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--exclusions", default="configs/exclusions.yaml")
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()

    P = pathlib.Path(a.processed)
    Q = pd.read_parquet(P / "tile_quality.parquet")
    if "geometry_id" not in Q.columns:
        raise SystemExit("tile_quality.parquet comes from an older export without a geometry_id. Remove "
                         "configs/exclusions.yaml, rerun build_regions.py and export_hr_tiles.py, then this script.")
    geom = json.loads((P / "regions_summary.json").read_text()).get("geometry_id")
    Q = Q[(Q["geometry_id"] == geom) & Q["region_id"].str.contains("_v0_")]
    if Q.empty:
        raise SystemExit("no tile measurements for the current build: rerun export_hr_tiles.py first")
    keys = Q["region_id"].map(tl.region_key)
    q = Q.assign(dataset=[k[0] for k in keys], source_image=[k[1] for k in keys])

    # A: detail score
    qa = q[(q["frac_black"] <= MAX_BLACK) & q["hf_ratio"].notna()]
    img = (qa.groupby(["dataset", "source_image"])["hf_ratio"]
           .agg(score=lambda s: s.quantile(TILE_Q), n_tiles="size").reset_index())
    xv, dv = img[img["dataset"] == "xview"]["score"], img[img["dataset"] == "dota"]["score"]
    thr_a = WITHIN_FACTOR * float(dv.median()) if a.rule != "v1" else float(np.quantile(xv, REF_Q))
    img["flag_detail"] = (img["dataset"] == "dota") & (img["score"] < thr_a)

    # B: enlargement estimate (DOTA images, plus a sample of xView images as a check)
    dota_keys = img[img["dataset"] == "dota"]["source_image"].tolist()
    xv_keys = img[img["dataset"] == "xview"]["source_image"].tolist()
    xv_keys = list(np.random.default_rng(0).choice(xv_keys, min(a.check_xview, len(xv_keys)), replace=False)) \
        if a.check_xview else []
    print(f"estimating enlargement from tile spectra: {len(dota_keys)} DOTA + {len(xv_keys)} xView images ...")
    spectra = image_spectra(P, q, dota_keys + xv_keys)
    fits = {k: tl.blur_fit(v) for k, v in spectra.items()}
    nan = dict(sigma=np.nan, alpha=np.nan, snr_coarse=np.nan, rel_err=np.nan, evidence=np.nan)
    img["sigma_px"] = img["source_image"].map(lambda k: fits.get(k, nan)["sigma"])
    img["alpha"] = img["source_image"].map(lambda k: fits.get(k, nan)["alpha"])
    img["fit_rel_err"] = img["source_image"].map(lambda k: fits.get(k, nan)["rel_err"])
    img["snr_coarse"] = img["source_image"].map(lambda k: fits.get(k, nan)["snr_coarse"])
    # diagnostic only (not part of the rule): how much better the best blurred model fits than
    # the best sharp one (sigma <= 0.5). Near 1 = the data cannot tell blur from weak detail.
    img["blur_evidence"] = img["source_image"].map(lambda k: fits.get(k, nan)["evidence"])
    img["k_est"] = img["sigma_px"].map(tl.enlargement_from_sigma)
    img["flag_enlarged"] = (img["dataset"] == "dota") & (img["k_est"] >= K_MIN)

    if a.rule == "v3":
        img["excluded"] = img["flag_detail"] & img["flag_enlarged"]
        rule_txt = (f"v3: detail score below {WITHIN_FACTOR} x DOTA median ({thr_a:.4f}) AND "
                    f"enlargement estimate k >= {K_MIN}")
    else:
        img["excluded"] = img["flag_detail"]
        rule_txt = f"{a.rule}: detail score below {thr_a:.4f}"

    # ships: inside regions (what the benchmark searches) and in the whole image
    R = pd.read_parquet(P / "regions.parquet")
    T = pd.read_parquet(P / "tiles.parquet", columns=["region_id", "y_count", "y_present"])
    R0 = R[R["variant"] == 0][["region_id", "source_image"]]
    TT = T.merge(R0, on="region_id")
    ships = TT.groupby("source_image").agg(ships_in_regions=("y_count", "sum"), target_tiles=("y_present", "sum"))
    nreg = R0.groupby("source_image").size().rename("n_regions")
    I = pd.read_parquet(P / "images.parquet").set_index("source_image")["n_targets"].rename("ships_in_image")
    img = img.join(ships, on="source_image").join(nreg, on="source_image").join(I, on="source_image")

    img = img.sort_values(["dataset", "excluded", "score"], ascending=[True, False, True])
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img.to_csv(out / "blur_rule.csv", index=False)

    d = img[img["dataset"] == "dota"]
    print(f"\nrule {rule_txt}")
    print(f"DOTA: {len(d)} images | flag A (detail) {int(d.flag_detail.sum())} | flag B (k >= {K_MIN}) "
          f"{int(d.flag_enlarged.sum())} | EXCLUDED (both) {int(d.excluded.sum())}")
    cols = ["source_image", "score", "sigma_px", "k_est", "blur_evidence", "flag_detail", "flag_enlarged", "excluded", "n_regions",
            "target_tiles", "ships_in_regions", "ships_in_image"]
    show = d[d["flag_detail"] | d["flag_enlarged"]][cols]
    if len(show):
        print("\nimages flagged by at least one measure:")
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    ex, keep = d[d["excluded"]], d[~d["excluded"]]
    print(f"\nships in regions: excluded images {int(ex.ships_in_regions.sum())} of {int(d.ships_in_regions.sum())} "
          f"({ex.ships_in_regions.sum() / max(1, d.ships_in_regions.sum()):.1%}); target tiles "
          f"{int(ex.target_tiles.sum())} of {int(d.target_tiles.sum())}")
    print(f"DOTA test set: primary {len(keep)} images / {int(keep.n_regions.sum())} regions; "
          f"sensitivity (all) {len(d)} images / {int(d.n_regions.sum())} regions")
    xk = img[(img["dataset"] == "xview") & img["k_est"].notna()]["k_est"]
    if len(xk):
        print(f"sanity check, xView k_est on {len(xk)} images (genuine 0.3 m, expect about 1): "
              f"median {xk.median():.2f}, max {xk.max():.2f}, share >= {K_MIN}: {(xk >= K_MIN).mean():.0%}")
        if (xk >= K_MIN).mean() > 0.10:
            print("  WARNING: measure B calls more than 10 % of genuine xView images enlarged, so it is not "
                  "reliable on this imagery. Report this to the team before using rule v3.")

    plot_spectra(spectra, d[d["flag_detail"] | d["flag_enlarged"] | (d["k_est"] >= 1.5)], out / "blur_spectra.png")
    ids = " ".join(k.split("/")[1] for k in show["source_image"])
    if ids:
        print(f"review by eye: python scripts/blur_review_sheet.py --images {ids}")

    if a.write:
        doc = {"rule": f"DOTA image excluded if {rule_txt} (scripts/blur_rule.py --rule {a.rule})",
               "threshold_detail": round(thr_a, 6), "k_min": K_MIN, "date": datetime.date.today().isoformat(),
               "dota_blur": sorted(ex["source_image"].tolist())}
        pathlib.Path(a.exclusions).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.exclusions).write_text(yaml.safe_dump(doc, sort_keys=False))
        print(f"written: {a.exclusions}. Now rerun build_regions.py: excluded DOTA regions become split "
              f"'test_crossdata_excluded' (kept for the sensitivity analysis); no re-export needed.")


if __name__ == "__main__":
    main()
