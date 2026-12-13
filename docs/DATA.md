# DATA.md: datasets, provenance and the Stage 1 data base

Owner: P1. Last updated: 13 December 2026. Numbers come from `scripts/verify_xview.py`,
`feasibility.py`, `build_regions.py`, `spot_check.py` and `export_hr_tiles.py`.

**All lower-resolution data in this project is simulated** from the high-resolution
images. No real multi-sensor imagery is used for MR or LR.

---

## 1. xView (training, validation and in-distribution test)

| Item | Value |
|---|---|
| Official source | challenge.xviewdataset.org (registration, Data Use Agreement accepted) |
| Licence | CC BY-NC-SA 4.0 (stated on the official download page) |
| Where we got the files | Kaggle mirror `hassanmojab/xview-dataset`, Version 1. The official download server returned HTTP 503 on 8 December 2026 (`api-main.xviewdataset.org/download`), and the old CloudFront link returned 403. |
| Mirror check | 846 training TIFs (matches the official count), `xView_train.geojson` 372 MB, every image readable. The official SHA1 for `train_images.zip` (`dce357ce3e7fff6ee28107e9211b793054979166`) **cannot be checked**: the mirror serves the images already unpacked, not the original zip. Instead, the SHA256 of every TIF we use is recorded in `results/stage1/xview_sha256.csv`, so teammates can check that their copies match ours. |
| Imagery | WorldView-3, 0.3 m, RGB uint8, scenes 2,426 to 3,325 px high and 2,576 to 5,121 px wide |
| Boxes | 601,937 in the training geojson |
| Target class | Vessels, type_ids 40, 41, 42, 44, 45, 47, 49, 50, 51, 52 (Maritime Vessel, Motorboat, Sailboat, Tugboat, Barge, Fishing Vessel, Ferry, Yacht, Container Ship, Oil Tanker). Confirmed against the type_id-to-name mapping in Ultralytics' `xView.yaml` (type_ids 40-52 map to these ten names; 43, 46 and 48 are not used). The official FORMAT tab could not be reached (server down), so this is a cross-check against a widely used third-party mapping, not the official page. |
| Vessel boxes | 5,141 in 160 images; 5,032 used in 159 images after cleaning |

**Known quirks and how we handle them**
- `1395.tif` appears in the labels but has no image file (known xView issue). Skipped.
- 9 boxes have zero area (all classes). Dropped.
- 109 vessel boxes (about 2 %) have centres outside the image. Dropped; one image lost all
  its vessels this way. Image sizes were checked and are not swapped.
- Some scenes have black no-data areas (for example 1938, 1928, 1472, 2468).
- Scenes are very dark (median tile brightness 38 of 255). Feature extraction must
  normalise contrast.
- Some scenes contain haze or cloud (for example 2505).

## 2. DOTA v1.0 (cross-dataset test only)

| Item | Value |
|---|---|
| Source | captain-whu.github.io/DOTA (Google Drive), v1.0 |
| Terms | Academic use only; commercial use of the images and annotations is prohibited. Google Earth images must also follow Google Earth's terms of use, and work using DOTA should cite it (Xia et al., CVPR 2018). Source: the usage-licence section of the DOTA site (captain-whu.github.io/DOTA), as reproduced on the torchgeo/dota dataset card. Every ship in our DOTA regions comes from GoogleEarth images, so the Google Earth terms apply to all DOTA data we use. **Practical rule:** DOTA and xView tiles and caches are shared only inside the team (private drive), never in the public GitHub repo. Small illustrative figures (for example `blur_zoom_dota.png`) are kept, as is usual in academic papers. |
| Used | train (1,411) and val (458) images; official `labelTxt-v1.0` oriented boxes with `imagesource` and `gsd` headers |
| Not used | test images (no public labels), v1.5 labels, horizontal-box labels |
| Ships | 37,028 ship boxes in 434 images |
| Metadata | 2 images missing GSD, 0 missing source. Sources with ships: GoogleEarth 343 images (GSD median 0.25 m), GF 81 (1.0 m), JL 10 (0.72 m) |

**Resolution policy:** never upsampled. Images with unknown GSD, GSD below 0.05 m
(implausible header values, 21 images) or above 0.5 m (572 images) are dropped. Kept
images range from 0.10 to 0.41 m (median 0.18 m). With native tiers, a 256 px tile covers
26 to 106 m (median 46 m); an xView tile covers 77 m.

**Known quirks**
- Non-rectangular images with black borders (for example P0001, P1382, P2642, P2645, P2789).
- A batch of images is much blurrier than its stated GSD suggests (see section 5).
- Some ships are unlabelled (for example a boat at the pier in P0945 tile 24).

## 3. Regions, tiles and splits

Settings (`regions_summary.json`): relaxed rule (at least 3 positive tiles, at most 40 %),
12 x 12 grid of 256 px tiles (smaller when the image is smaller, minimum 4 x 4), 5 folds by
source image (seed 13), design `dota_heldout`, 4 grid offsets for training augmentation.

| | xView | DOTA |
|---|---|---|
| Canonical regions | 90 (in 90 images) | 106 (in 101 images) |
| Strict-rule subset (at least 5 tiles, at most 30 %) | 66 | 67 |
| Grid sizes | 9 x 11 to 12 x 12 | 4 x 4 to 12 x 12 (23 regions are 12 x 12) |
| Tiles | 11,134 | 8,550 |
| Positive tiles | 976 (8.8 %) | 1,341 (15.7 %) |
| Target tiles per region | median 7 (3 to 41) | median 9 (3 to 46) |
| Vessels per positive tile | median 2 (max 94) | median 2 (max 54) |
| Augmentation variants | 263 | 289 (not used: DOTA is test-only) |

| Split (default view, test = fold 0) | xView images | DOTA images |
|---|---|---|
| train | 54 | 0 |
| val | 18 | 0 |
| test (rotated over 5 folds for the final evaluation) | 18 | 0 |
| test_crossdata | 0 | 101 |

**106 regions from 101 DOTA images:** five images (P1387, P1426, P1427, P2758, P2759) are wide
enough for two side-by-side 12-tile windows.

**DOTA resolution:** of the 101 test images, 99 are at or finer than 0.3 m and 2 are 0.4 to
0.5 m. See CHANGELOG (d) for the common 0.3 m grid proposal.

**Label rule:** a tile is positive if at least one vessel box centre lies inside it.
Large ships that span several tiles count only in their centre tile (open question, see
CHANGELOG).

## 4. Label checks

| Check | Result |
|---|---|
| Spot check seed 1 (10 positive + 10 negative tiles per dataset) | 0 mismatches between stored and recomputed labels; boxes sit on ships |
| Spot check seed 2 | 0 mismatches; boxes sit on ships |
| Sheets | `results/stage1/spot_check_{xview,dota}_seed{1,2}.png` |

## 5. Tile quality (`data/processed/tile_quality.parquet`)

19,684 HR tiles exported to `data/processed/tiles_hr/` (1.5 GB, about 20 minutes).

| | xView | DOTA |
|---|---|---|
| Tiles more than 50 % black (no data) | 45 | 20 |
| Positive tiles more than 50 % black | 2 in total | |
| Regions with over 10 % such tiles | 2 (1928, 1938) | 1 (P0001) |
| Median tile brightness | 38 | 79 |

The "any no-data" count (1,525 xView tiles) mostly reflects very dark water, not missing
data, so it is not used.

**Blur.** An image is flagged if its sharpness (75th percentile of tile Laplacian
variance) is below a quarter of its dataset's median. This also flags water-heavy, hazy and
black-bordered scenes, so flags are reviewed by eye, not applied automatically.
- DOTA, clear cluster (sharpness 5 to 15, an order of magnitude below the threshold of 143):
  P1382, P1386, P1389, P1426, P1427, P1428, P1429, P1431. P1426 and P1427 are visibly
  enlarged in the spot checks.
- DOTA, to review by eye (17 to 41): P2740, P2709, P2741, P2710, P2285, P2747, P2704, P2678,
  P2771, P2726, P2282, P2770, P2283, P1387. P2285 shows crisp boats on smooth water, so
  water alone can explain a low score.
- xView flags (23 images) are mostly dark water, haze (2505) or black borders (1928, 1938,
  1472, 2468). xView is not filtered for blur.

**Blur exclusion, final (rule v3, CHANGELOG 2026-12-13 (g)).** The by-eye lists above are
superseded. A DOTA image is excluded if both the detail score (A) and the spectral
enlargement estimate (B, k >= 2) flag it: P2729, P1428, P2283, P1427, P1429, P1426, P2282,
P2285. Their regions stay in the tables as split `test_crossdata_excluded`, and every DOTA
result is reported on 44 images (primary) and on all 52 (sensitivity).

| | value |
|---|---|
| DOTA images, B estimated / NaN | 52 / 0 (xView check: 30 / 0) |
| Ships in regions lost | 548 of 6,403 (8.6 %); target tiles 148 of 753 |
| Loss by ship length | <10 m 24/2,599 (0.9 %); 10-20 m 269/3,154 (8.5 %); 20-50 m 242/538 (45.0 %); >=50 m 13/112 (11.6 %) |
| Loss by DOTA 'difficult' flag | not difficult 496/6,284 (7.9 %); difficult 52/119 (43.7 %) |
| Loss by imagery source | all ships in regions are GoogleEarth: 548/6,403 (8.6 %) |
| xView check on measure B (30 images) | median k 1.00, max 2.10, 3 % at k >= 2 |

Detail in `results/stage1/blur_loss.csv` (tables) and `blur_loss_ships.csv` (one row per ship).

**What the exclusion changes.** The loss is not uniform. Excluded images hold 45 % of the
20-50 m ships (spread over all 8 images: P2729 83, the P1426-P1429 batch 92 together, the
marinas P2282, P2283, P2285 67 together), so the primary 44-image set has
fewer mid-size boats (5.1 % of ships instead of 8.4 %) and is weighted further towards
small boats. This is why every DOTA table also reports all 52 images. Supporting evidence
that the excluded images really are degraded: DOTA's own annotators marked 9.5 % of their
ships 'difficult' (52 of 548) against 1.1 % in the kept images (67 of 5,855), a judgement
made independently of both measures (dense packing can also cause the flag).

## 6. Resolution check

`results/stage1/resolution_sheet_x4x8_seed1.png` (plain area downsampling, before the
week 4 degradation model): large ships, barges and dense marinas remain visible at LR;
small isolated boats almost disappear at LR on xView (2.4 m). Tier factors 4 and 8 kept.
With native tiers DOTA's LR is 0.8 to 3.3 m (median about 1.4 m), finer than xView's 2.4 m,
so the DOTA test is easier at LR. See CHANGELOG for the fixed-resolution-tier option.

## 7. Degradation (week 4): how MR and LR are simulated, and where the numbers come from

All MR (1.2 m) and LR (2.4 m) imagery is **simulated** from the 0.3 m HR tiles by
`src/data/degrade.py`. The parameters are **chosen defaults, not fitted to any real sensor**.
The execution plan intended to fit them on WorldStrat SPOT/Sentinel-2 pairs; that was dropped
because the dataset was not downloaded and a fit at 1.5 m / 10 m would transfer only
approximately to 0.3 m imagery. Every result must therefore be read as "under this simulated
sensor", and the write-up must say so.

| Step | Parameter (configs/degradation.yaml) | Value | Why this value |
|---|---|---|---|
| Optical blur before resampling | `blur_ratio`: Gaussian sigma = strength x 1.0 x 0.5 x factor (HR px) | MR sigma 2 px, LR 4 px at strength 1 | Common simulation heuristic: blur with sigma about half the new pixel size so the coarse image is not aliased. Not measured. |
| Pixel integration | area (box) resampling | factor 4 (MR), 8 (LR) | A coarse pixel averages the ground it covers. |
| Scene radiometric shift | `gain_range`, `bias_range` | gain 0.95 to 1.05, bias -5 to +5 grey levels, one draw per scene | Different acquisitions differ in brightness and contrast; shared by all tiles of a region. Size chosen, not measured. |
| Sensor noise | variance = strength^2 x (4 + 0.05 x signal) | about 2 grey levels in dark areas, 3 at mid-grey | Plausible size for 8-bit products, signal-dependent like photon noise. Chosen, not measured. |
| Shift-test family | `motion_jpeg` | motion blur 0.75 x factor px, JPEG quality 40 to 70 | Deliberately different artefacts, used only for robustness tests. |
| Strengths | `strengths` | 1.0 (default), 1.5, 2.0 | Robustness tests: blur and noise scale with strength. |

**What this means for claims:** comparisons between methods under the same simulation are
fair; absolute numbers (how well LR finds vessels) depend on these choices. The strength 1.5
and 2.0 runs and the motion+JPEG family show how sensitive conclusions are to them. Fitting
on real image pairs remains possible later and would change only `blur_ratio` and the noise
terms. With the common 0.3 m grid both datasets use exactly the same degradation.

Visual check: `results/stage1/degradation_grid_*.png`. Cache: `data/processed/degraded/`.
Novelty check and the visual active search protocol: `docs/GATE0.md`.

## 8. Files

| File | Contents |
|---|---|
| `data/processed/image_sizes.csv` | xView image sizes |
| `data/processed/images.parquet` | one row per source image, with metadata and `kept` |
| `data/processed/regions.parquet` | one row per region (canonical and variants), with fold and split |
| `data/processed/tiles.parquet` | one row per tile: labels and pixel position |
| `data/processed/tile_quality.parquet` | no-data fraction, sharpness, brightness per exported tile |
| `data/processed/regions_summary.json` | settings and per-fold counts |
| `data/processed/tiles_hr/{region_id}/{tile_id}.png` | HR tiles, canonical regions only |

Rebuild from raw data (from the project folder):
```
python scripts/verify_xview.py --root data/raw/xview
python scripts/build_regions.py --xview data/raw/xview --dota data/raw/dota --offsets 4
python scripts/export_hr_tiles.py
```
