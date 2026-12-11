# Changelog: decisions and contract changes

Every entry is fixed once agreed. Changing one needs all four people and a new entry.
Rules marked **[pre-registered]** must be settled from data counts only, before any
model is trained, and must not be revisited after results are seen.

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
