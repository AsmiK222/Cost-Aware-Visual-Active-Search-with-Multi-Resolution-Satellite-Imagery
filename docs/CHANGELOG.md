# Changelog: decisions and contract changes

Every entry is fixed once agreed. Changing one needs all four people and a new entry.
Rules marked **[pre-registered]** must be settled from data counts only, before any
model is trained, and must not be revisited after results are seen.

---

## 2026-12-12 (e): Blur rule revised (v1 over-flagged), before any model result on DOTA

**Status:** proposed by P1; **needs P2's approval before it is applied.**

**What happened:** rule v1 (threshold = 1st percentile of xView image scores, 0.2025) flagged
21 of the 52 DOTA test images. xView keeps raw sensor texture (median score 2.10), while
Google Earth imagery is smoothed and compressed, so v1 mostly measured the processing
pipeline, not enlargement. The DOTA scores show a clear cluster of 11 images at 0.018 to 0.063
(including P1426 to P1429, seen enlarged by eye), a gap of about 2x, then a continuum from
0.134 upward that mixes flagged and kept images (e.g. P2704 0.134 flagged, P2678 0.216 kept).

**Rule v2:** same image score (90th percentile of tile hf_ratio, tiles at most 20 % black);
threshold = **0.25 x the median DOTA image score** (an outlier rule within the dataset, as
for the earlier sharpness flag). Expected to flag the clear cluster only; to be confirmed by
running `blur_rule.py` (report mode) and the review sheet before `--write`.

**Why this is still a clean decision:** no model has been evaluated on DOTA. The only DOTA
numbers computed so far are the Random and Oracle reference policies, which use no image
content and carry no information about which images favour any method. v1's output is kept
in this log; both versions are reported in the write-up.

**Tooling:** `tile_quality.parquet` now keeps the measurements of excluded images (tagged
with `geometry_id`), so the rule always sees the full image set; `blur_rule.py` refuses a
quality file without a `geometry_id`; `blur_review_sheet.py` can show excluded images.

---

## 2026-12-11 (d): Team decisions after P2's review

**Status:** P1 and P2 agree; P3 and P4 to confirm. All decided from data only, before any DOTA result.

1. **Resolution.** Proposal (P2): a **common 0.3 m HR grid**: DOTA images finer than 0.3 m are
   downsampled to 0.3 m (`--mode down_to`), never upsampled. Only 2 of the 101 DOTA test images
   are coarser than 0.3 m (both 0.4 to 0.5 m); with `--gsd-max 0.3` they are dropped. Then HR,
   MR (1.2 m) and LR (2.4 m) and the tile footprint (77 m) are identical on both datasets, and
   `tier_mode` native and fixed give the same result. **Cost:** downsampling shrinks the fine
   DOTA images, so fewer windows qualify: about 54 test images instead of 101 (feasibility,
   relaxed rule). Still above 25. To confirm with `feasibility.py --mode down_to --gsd-max 0.3`.
2. **Blur exclusions: objective rule** (`scripts/blur_rule.py`), fixed now:
   image score = 90th percentile over its tiles (frac_black <= 0.2) of hf_ratio (spectral power
   at 0.25 to 0.5 cycles/px over power at 0.05 to 0.25 cycles/px); threshold = 1st percentile of
   the xView image scores; DOTA images below it are excluded (`configs/exclusions.yaml`). Computed
   on the tiles of the build that will be evaluated. The earlier Laplacian measure is not used:
   it scored crisp calm-water images (e.g. P2285) as blurry. Known limit: mild (about 2x)
   enlargement can pass the rule.
3. **Labels:** centre rule kept. New tile columns `partial_frac` (largest share of any vessel
   box centred in another tile, exact polygon clipping) and `y_partial` (partial_frac >= 0.10),
   so P2 can mask fragment tiles in scorer training.
4. **Black borders kept.** New tile column `frac_black` (share of exactly black pixels),
   written by `export_hr_tiles.py`. P2 normalises contrast on non-black pixels (same definition).
5. **Folds:** every kept xView image gets a fold in `images.parquet` (not only images with
   regions); regions inherit their image's fold; region folds are unchanged.
6. **DOTA evaluation model (open, P3 to weigh in).** (A) Proposed: evaluate each of the 5 CV
   fold models on all DOTA regions and report the mean, with a bootstrap over DOTA images and the
   spread across folds. No extra training; every model was tuned without DOTA. (B) Alternative:
   one model per method and seed trained on all xView folds with the CV-chosen settings. Uses
   25 % more data, costs one extra training run per method and seed. If both are run, A is the
   primary result.
7. **Counts clarified:** 106 DOTA regions come from 101 images because 5 images are wide enough
   for two side-by-side 12-tile windows (P1387, P1426, P1427, P2758, P2759).
8. **Safety:** `regions_summary.json` records a `geometry_id`; `export_hr_tiles.py` refuses to
   reuse tiles exported for a different geometry (`--overwrite` to rebuild).

---

## 2026-12-11 (c): Week 4 degradation model, literature defaults

**Status:** implemented; to freeze at M1 after the tier-mode decision.
- `degrade()` follows plan 4.5: Gaussian PSF (sigma = strength x blur_ratio x 0.5 x factor),
  area resampling, per-scene gain [0.95, 1.05] and bias [-5, 5], noise variance
  strength^2 x (4 + 0.05 x signal). Shift family: motion blur + JPEG (quality 40 to 70).
- **Not fitted on WorldStrat** (not downloaded). Parameters are literature defaults; reports
  must say so. Fitting remains optional and would only change `blur_ratio` and the noise terms.
- `tier_mode` switch (`native` or `fixed`) so the open decision needs no code change. The
  cache folder name records the mode.
- Gain and bias are per scene, not per tile, so tiles of one region share a radiometric shift.

---

## 2026-12-11 (b): Open decisions from the week 3 checks, to settle before M1

**Status:** open, for kickoff. All are decided from data inspection only, before any training.

1. **DOTA blur drop list.** Proposal: drop the 8 DOTA images in the clear blur cluster
   (P1382, P1386, P1389, P1426, P1427, P1428, P1429, P1431; sharpness 5 to 15 versus a
   threshold of 143), and decide the 14 borderline images by eye with
   `scripts/blur_review_sheet.py`. The DOTA test set would shrink from 101 to at most 93
   images. xView is not filtered.
2. **Fixed-resolution tiers.** HR stays native; MR = 1.2 m and LR = 2.4 m for every image
   (DOTA is only ever downsampled, by about 5 to 17 times). Makes LR the same "product" on
   both datasets; today DOTA's native-tier LR is 0.8 to 3.3 m. Changes `degrade()`.
3. **Centre versus overlap labelling.** Large ships are visible in neighbouring tiles that
   are labelled negative (xView 1379 t107, 2557 t116; DOTA rows in the spot checks). Overlap
   labelling (for example positive if a tile holds at least 25 % of a box) is a contract change.
4. **No-data tiles.** Only 65 of 19,684 tiles are more than half black (2 of them positive),
   in 3 regions with over 10 % such tiles. Proposal: keep them and document, no masking.

---

## 2026-12-11: Outcome of the 2026-12-09 rules on the full data (counts only, no training)

**Status:** proposed by P1, to confirm at kickoff.

**Data:** xView 846 images, 5,032 vessel centres in 159 images (109 boxes with centres
outside the image dropped). DOTA v1.0 train+val 1,869 images, 37,028 ship centres in
434 images; 2 missing GSD, 0 missing source.

**DOTA sources with ships:** GoogleEarth 343 images (GSD median 0.25 m), GF 81 (all 1.0 m),
JL 10 (all 0.72 m).

**Decisions that follow from the pre-registered rules:**
1. `gsd_max` = **0.5 m**, mode = **native**. 0.5 m keeps every GoogleEarth image a 0.3 m
   xView-like analyst would call high resolution; `down_to` would halve DOTA
   (101 to 54 images). The footprint difference (DOTA median 46 m, range 26 to 106 m,
   versus 77 m for xView) is reported as part of the cross-dataset shift.
2. GSD below 0.05 m is treated as unreliable (GoogleEarth includes a header value of
   0.00) and dropped, like unknown GSD.
3. **S4 is not available:** at 0.5 m only GoogleEarth survives (GF and JL are coarser), so
   "hold out one source" is the same as holding out all of DOTA.
4. **Design S2 applies:** DOTA has 101 eligible images (at least 25). DOTA is a
   cross-dataset test only (`split = test_crossdata`), never used for training,
   validation, tuning or calibration.
5. **CV is triggered for xView:** the in-distribution test fold has 18 source images
   (fewer than 25), so the final xView evaluation rotates over all 5 folds.
6. **DOTA evaluation with CV:** each of the 5 fold models is evaluated on all DOTA
   regions; the reported DOTA number is the mean over the 5 models, with a bootstrap over
   DOTA source images.

**Pool sizes:** xView 90 canonical regions (18 per fold) plus training variants; DOTA
106 regions in 101 images. Strict-rule subset: 133 regions in 130 images (both datasets).

**Known risk to discuss:** tiles are labelled by box centre. At DOTA's smaller footprint a
large ship spans several tiles, but only its centre tile is positive. If the scorer struggles
on DOTA for this reason, consider labelling by box overlap (a contract change).

---

## 2026-12-09: Region pool, DOTA policy, folds, CV and statistics

**Status:** proposed by P1, to confirm at kickoff.
**Why:** xView has vessels in only 160 of 846 training images. The original rules
(12 x 12 grid, at least 5 vessel tiles, at most 30 %) give 66 regions from 66 images,
about 13 test images. That is too few for useful confidence intervals.

### 1. Eligibility rules
- Main pool: **relaxed rule**, at least 3 positive tiles and at most 40 % positive tiles.
- Every region also carries a `strict` flag (at least 5 tiles, at most 30 %).
- **Results are always reported on the strict-rule subset as well as the full pool**,
  so relaxing the rule cannot look like cherry-picking.

### 2. DOTA ships: resolution policy
- **DOTA is never upsampled.** Upsampling coarse images invents detail, so the "HR"
  tier would not really be high resolution.
- Tiers are relative to each image's native resolution: HR = native, MR = native / 4,
  LR = native / 8. Tier costs are unchanged (MR 1.0, HR 4.0).
- Each image's native GSD is read from its label header and stored (`gsd_native`).
- Images with **unknown GSD** or **GSD coarser than `gsd_max`** are dropped.
  `gsd_max` = 0.5 m is the proposal; **[pre-registered]** confirm it at kickoff from
  `feasibility.py` counts only.
- **Open choice for kickoff:** `native` (default) or `down_to`. With native tiers, a
  256 px tile covers a different ground area per image (for example 38 m at 0.15 m GSD,
  77 m for xView). `down_to` downsamples images finer than 0.3 m to 0.3 m (never up), so
  footprints match xView. `feasibility.py` prints the footprint range to decide.
- Results are reported **per dataset (xView, DOTA) and pooled**.

### 3. Folds and splits **[pre-registered]**
- 5 folds by **source image**, stratified by dataset, balanced by region count,
  seed 13. Stored as `fold` in `regions.parquet`. All regions and augmentation
  variants of one image share its fold.
- Default view: test = fold 0, val = fold 1, train = folds 2 to 4 (`split` column).

### 4. Evaluation design (choose at kickoff from counts) **[pre-registered]**
DOTA as a cross-dataset test is the cleanest generalisation result, so do not pool it
by default. Decide in this order, using `feasibility.py` section 2 and 3 only:

1. **S4, hold out one DOTA source:** use it if DOTA source metadata is reliable (fewer
   than 10 % of ship images with unknown source) and the held-out source has at least
   25 eligible images. Train on xView plus the other DOTA sources.
2. **S2, all of DOTA held out:** otherwise, if DOTA has at least 25 eligible images.
   Train and validate on xView only.
3. **S3, pooled with stratified folds:** only if neither holds.

Whichever design is chosen, the in-distribution test set also follows rule 5.

### 5. Cross-validation trigger **[pre-registered]**
- **If the primary in-distribution test set has fewer than 25 source images, the
  final evaluation rotates the test fold over all 5 folds** and pools the
  out-of-fold results. This is decided from region counts in Stage 1, not from results.

### 6. Scope of cross-validation (keeps Stage 4 affordable)
CV is expensive: per fold it needs new scorer heads (with their own inner 3-fold
cross-fitting), a belief model, VOI labels and a VOI model, plus PPO runs. So:
- In CV, train only the **verdict-critical pieces**: PPO without VOI (A), PPO with VOI
  (B), and baselines that need fitting or tuning (scorer heads, belief model,
  ThresholdRule thresholds, VOI model).
- Use **3 seeds** per fold in CV (5 seeds on fold 0 as before).
- Variants C and D, the fusion ablation and the shift tests run on fold 0 only.
- Untrained baselines (Random, OneShotTopK, GreedyVOI) run on every fold, which is cheap.
- The **VOI verdict rule is applied once, on the pooled out-of-fold results**.

### 7. Statistics
- Confidence intervals use a **cluster bootstrap over source images**, not regions,
  because regions from one image are correlated (`src/eval/stats.py`).
- Method comparisons use the **paired** version: the same resampled images for both.

### 8. Training augmentation (train folds only, never evaluation)
- **Grid offsets:** variants shifted by half a tile (4 variants, `variant` > 0) built in
  Stage 1. Cost for P2: features for up to 4x the training tiles.
- **Grid flips and rotations (8 symmetries):** applied to the tile grid at `reset()` in
  training. Free, because the agent sees only per-tile scores and maps, not pixels.
  If any later design feeds tile embeddings to the agent, this must be revisited.
- **Degradation-seed jitter:** k degradation seeds per training tile (propose k = 2).
  Cost for P2: k times the LR and MR features for training tiles.

### Files changed
- `regions.parquet`: new columns `dataset, source, gsd_native, gsd_effective, scale,
  variant, offset_y, offset_x, strict, fold, split, tile_ground_m, image_file`.
- New `images.parquet`: per-image metadata, including whether it was kept.
- New `regions_summary.json`.
- `tiles.parquet`: new columns `px_y0, px_x0` (tile corner in effective-resolution pixels).
