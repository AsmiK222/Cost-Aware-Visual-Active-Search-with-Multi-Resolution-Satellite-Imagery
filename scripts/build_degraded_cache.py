"""Build the MR/LR tile cache from the HR tiles (Stage 1, week 4).

Writes data/processed/degraded/{tier_mode}_{family}_s{strength}/{tier}/{region_id}/{tile_id}.png
and a manifest.json per folder recording the frozen parameter hash. Existing tiles are
skipped; a folder built with different parameters is refused unless --overwrite.

Usage (from the project folder):
    python scripts/build_degraded_cache.py                         # strength 1.0, gaussian, MR+LR
    python scripts/build_degraded_cache.py --strengths 1.5 2.0      # shift tests
    python scripts/build_degraded_cache.py --families motion_jpeg
"""
import argparse
import json
import pathlib
import shutil
import sys
import time

import pandas as pd
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data.degrade import degrade, load_params, params_hash, scene_seed_for, tile_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/degradation.yaml")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--strengths", type=float, nargs="+", default=[1.0])
    ap.add_argument("--families", nargs="+", default=["gaussian"])
    ap.add_argument("--tiers", nargs="+", default=["MR", "LR"])
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    params = load_params(a.config)
    h = params_hash(params)
    if not params.get("version_hash"):
        print("WARNING: degradation parameters are not frozen yet (run: python -m src.data.degrade --freeze)")
    P = pathlib.Path(a.processed)
    R = pd.read_parquet(P / "regions.parquet")
    R = R[R["variant"] == 0].set_index("region_id")
    hr_root = P / "tiles_hr"
    jobs = [(rid, f) for rid in R.index for f in sorted((hr_root / rid).glob("*.png"))]
    if not jobs:
        raise SystemExit(f"No HR tiles under {hr_root}. Run scripts/export_hr_tiles.py first.")

    for fam in a.families:
        for s in a.strengths:
            root = P / "degraded" / f"{params['tier_mode']}_{fam}_s{s}"
            man = root / "manifest.json"
            if man.exists():
                old = json.loads(man.read_text())
                if old.get("params_hash") != h:
                    if not a.overwrite:
                        raise SystemExit(f"{root} was built with parameters {old.get('params_hash')}, now {h}. "
                                         f"Use --overwrite to rebuild.")
                    shutil.rmtree(root)
            root.mkdir(parents=True, exist_ok=True)
            t0, done, skipped = time.time(), 0, 0
            for i, (rid, f) in enumerate(jobs, 1):
                tid = int(f.stem)
                gsd = float(R.at[rid, "gsd_effective"]) if "gsd_effective" in R.columns else 0.3
                hr = None
                for tier in a.tiers:
                    out = root / tier / rid / f"{tid}.png"
                    if out.exists():
                        skipped += 1
                        continue
                    if hr is None:
                        hr = Image.open(f).convert("RGB")
                    arr = degrade(hr, tier, s, tile_seed(rid, tid, tier, s, a.base_seed), params=params,
                                  gsd_native=gsd, family=fam, scene_seed=scene_seed_for(rid, a.base_seed))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arr).save(out)
                    done += 1
                if i % 2000 == 0 or i == len(jobs):
                    print(f"  {root.name}: {i:,}/{len(jobs):,} HR tiles | written {done:,} | skipped {skipped:,} | "
                          f"{time.time() - t0:.0f} s")
            man.write_text(json.dumps(dict(params_hash=h, frozen=bool(params.get("version_hash")),
                                           tier_mode=params["tier_mode"], family=fam, strength=s,
                                           tiers=a.tiers, base_seed=a.base_seed, n_hr_tiles=len(jobs)), indent=2))
            print(f"done: {root}")


if __name__ == "__main__":
    main()
