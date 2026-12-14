# Gate 0: novelty check (P1's angle) and visual active search protocol

Searched 11 December 2026 by P1, and again on 13 December 2026, with web search over arXiv,
CVF, AAMAS, NSF-PAR and related pages. The second search found two more relevant papers
(CrossSO and EvoSearch, both from Wuhan University; added to the table below). The
Google Scholar "Cited by" check was then done by hand (see "Citation check" below).

## Verdict: passes with caveats

No paper found adds a **per-location choice of image resolution with a monetary cost**
to **sequential visual active search** with ground-truth-revealing queries. The closest
works each have one or two of our ingredients, never all of them together:

| Work | Sequential, budgeted | Chooses resolution per location | Cost is money for imagery | Learned value or policy | What differs from us |
|---|---|---|---|---|---|
| Visual active search, WACV 2024 (Sarkar et al.) | yes | no | no (unit or travel-distance cost) | RL policy | one resolution; queries reveal ground truth |
| DiffVAS, AAMAS 2026 (Sarkar, Sastry et al.) | yes | no | no | RL + diffusion | partially observable UAV glimpses, multi-class targets |
| **GeoDIVE**, 2026 (Iqbal, ..., Jacobs; arXiv 2611.05697) | yes | **yes** (descends a zoom pyramid) | no: cost is **encoder compute** | learned optimistic value (MLP), **not RL** | retrieval by image or caption, buildings/OSM features, no purchase of imagery. **Closest work: cite and distinguish.** |
| Cost-Aware Diffusion Active Search, 2026 (Banerjee, Schneider; arXiv 2602.19538) | yes | no | no: travel plus sensing time | diffusion lookahead | simulated 8 x 8 grid with point targets, not imagery |
| Active Geospatial Search, 2024 (Sarkar et al.) | yes | no | travel cost | hierarchical RL | tenant outreach, not imagery |
| Efficient object detection in large images, WACV 2020 (Uzkent et al.) | no (one-shot) | yes | yes (HR imagery is costly) | RL | picks resolution per patch up front, no sequential search |
| Scale-aware recognition under resource constraints, 2024 (arXiv 2411.00210) | budgeted | yes (LR vs HR models) | yes | learned | recognition, not search |
| Zoom-in multimodal agents for ultra-high-resolution remote sensing: **GeoEyes** (2026, arXiv 2602.14201), ZoomEarth (CVPR 2026), GeoVista (2026) | yes (multi-turn zooming) | yes (where to zoom in) | no: cost is model compute and tool calls | **RL** (GRPO) rewarding evidence gain | visual question answering with an MLLM, not budgeted search for many targets with paid imagery. **Cite: RL-learned zooming on satellite imagery is not new.** |
| **CrossSO**, "Observe Less, Understand More", ACM MM 2026 (Xie, ..., Xia, Wang; arXiv 2604.11415) | no: one decision per scene | yes, but two tiers only (10 m Sentinel-2 LR, 1 m NAIP HR) | yes in spirit: HR acquisition is the cost, measured as the share of HR area requested | learned tile scorer with a threshold, **not RL** | recognition and retrieval of land-use concepts, not search for targets; one-shot selection; unobserved tiles are filled in by prediction. **Cite: cost-aware choice of which tiles to buy at HR is not new.** |
| **EvoSearch**, 2026 (Xie, ..., Xia, Wang; arXiv 2611.32214) | yes (wide-area search, multi-step) | yes, two tiers (LR overview, on-demand HR patches) | partly: HR acquisitions and steps are counted; the headline cost is pixels processed | VLM agent trained with DPO on branch preferences, not reward-based RL | answers spatial-relational queries ("ponds near pools") on its own GeoSearchBench, no vessels, no xView/DOTA. **Closest in setting after GeoDIVE: cite and distinguish.** |
| Nonmyopic multifidelity active search, ICML 2021 (Nguyen, Modiri, Garnett) | yes | yes (fidelity) | yes | Bayesian policy, not learned from images | non-visual; our key baseline |

**What we can still claim:** a learned, budget-aware value of information for paid
resolution upgrades, inside a sequential visual search with a multi-fidelity belief, on
satellite tiles. **What we must not claim:** that resolution-aware or cost-aware
geospatial search is new (GeoDIVE, EvoSearch, CrossSO, Uzkent et al. and the scale-aware
paper all do parts of it), that buying high resolution only where it pays off is new
(CrossSO, EvoSearch), or that learning *where to zoom* with RL on remote-sensing imagery is new (GeoEyes,
ZoomEarth, GeoVista).

**Caveats (agreed with P2; updated 13 December 2026):** the claim rests on the combination
(sequential search for as many targets as possible + three paid imagery tiers with an MR
step + learned VOI + multi-fidelity belief + RL with a search reward), not on any one part.
The 13 December search narrowed the gap: EvoSearch already does sequential geospatial search
with an LR overview and costed HR patches. As far as the paper describes, it has no intermediate
paid tier, no reward for finding many targets under a hard imagery budget and no explicit
value-of-information module. The write-up should name EvoSearch and CrossSO next to GeoDIVE in the introduction.
The Google Scholar "Cited by" check (13 December 2026) found nothing closer.

**Action for the write-up:** add GeoDIVE and Cost-Aware Diffusion Active Search to the
related-work table (columns: sequential, budgeted, multi-resolution, learned, spatial,
visual). GeoDIVE's "learned optimistic value below each tile" is conceptually close to our
VOI module; the difference is what is being paid for (compute versus imagery) and that we
learn a policy with RL over a fused multi-fidelity belief.

## Citation check (Google Scholar, by hand, 13 December 2026)

- **WACV VAS paper:** cited by 16 (including duplicate versions). All read by title and
  abstract; **none** chooses image resolution per location with a cost.
- **GeoDIVE:** no citations yet.

| Citing paper | Verdict | Note |
|---|---|---|
| Visual-Language Active Search for wide-area RS imagery (Xu et al., Pattern Recognition 2026) | mention | VAS guided by language; follows the VAS setting (one resolution, no imagery cost) |
| Partially-supervised RL for VAS (Sarkar et al., NeurIPS 2023) | mention | VAS follow-up, one resolution |
| Active target discovery under uninformative priors (Sarkar, Ji, Vorobeychik, NeurIPS 2025) | mention | budgeted target discovery incl. remote sensing; no resolution tiers, not RL |
| Online feedback efficient active target discovery, DiffATD (Sarkar, Ji, Vorobeychik, NeurIPS 2025) | mention | budgeted sampling with a learned reward model; no resolution tiers |
| Amortized nonmyopic active search via deep imitation learning (Nguyen, Sarkar, Garnett, 2024) | mention | learned (imitation) policy for active search; non-visual; relevant to our multifidelity active-search baseline |
| DiffVAS (AAMAS 2026), GeoDIVE (2026), Active geospatial search (AAAI 2025) | already in the table above | |
| GOMAA-Geo (NeurIPS 2024), Search-TTA (2025), eviction outreach (AAMAS 2024), PFAS meta-learning (2026), street-image keywords (2025), visual SLAM (2026) | not relevant | geo-localisation, robot search, non-imagery or unrelated |

## Visual active search (WACV 2024) protocol, for the week 5 reproduction check

| Item | Their setting | Ours |
|---|---|---|
| Grid | Large image split into N non-overlapping cells; default N = 36 cells of 200 x 200 px; on xView N in {30, 48, 99} | up to 12 x 12 tiles of 256 px |
| Query | Inspects one cell and reveals the true binary label; utility 1 per cell with a target | paid MR/HR looks; found only at HR |
| Budget | C in {25, 50, 75} on xView | fraction of the cost of buying HR everywhere |
| Query cost | unit cost, or (in the main results) Manhattan distance between cells | MR 1, HR 4 |
| Metric | ANT, average number of targets found | AUSC, success, cost per target |
| Data | xView (about 3,000 px images; classes small car and building); DOTA rescaled to 1,200 x 1,200 | xView vessels; DOTA ships on the common 0.3 m grid (CHANGELOG (d)); 44-image primary set and 52-image sensitivity set |
| Split | xView 67 % train, 33 % test | 5 folds by image |
| Baselines | random search, greedy classification, greedy selection (Uzkent and Ermon), active learning, conventional active search | Random, OneShotTopK, ThresholdRule, GreedyVOI, multifidelity active search, HR-only PPO |
| Code | github.com/anindyasarkarIITH/VAS | |

Reported random-search ANT on xView small car: N = 30, C = 25/50/75: 3.41/3.95/4.52; N = 48: 3.20/3.66/4.11.
VAS: N = 30: 4.61/7.49/9.88; N = 48: 4.56/7.45/9.63.

**Reproduction plan (week 5):** reproduce their **random search** ANT for xView small car,
N = 30, with their grid and cost model, using their released code or a re-implementation
of the grid. Their policy (VAS) is a stretch goal. Because their main results use distance
costs, first confirm in their code which cost model the table uses.


## Reproduction result: random search, xView small car, N = 30 (13 December 2026)

Script: `scripts/repro_vas_random.py`; outputs in `results/stage1/repro_vas/`. Labels follow the
released code (small car = type_id 18, 500 px cells, `wv_util.chip_image` rule); cost =
Manhattan distance between consecutive cells; random search = uniform over unexplored cells;
ANT = target cells found per image; 200 episodes per image and budget; 95 % CI by bootstrap
over images; "33 % subsets" = spread over 200 random one-third test sets (the paper's split
is not published).

| Grid reading | Images | C = 25 (CI) | C = 50 (CI) | C = 75 (CI) |
|---|---|---|---|---|
| Paper, Table 1 | not stated | 3.41 | 3.95 | 4.52 |
| Random 2,500 x 3,000 crop (paper's text), first query free | 455 | **3.41** (3.19-3.62) | 6.46 (6.04-6.85) | 9.52 (8.89-10.10) |
| Released code (top-left 3,000 x 2,500 of original pixels), first query free | 673 | 3.07 (2.89-3.25) | 5.83 (5.50-6.18) | 8.59 (8.10-9.10) |
| Released code, first query from a corner | 673 | 2.57 (2.43-2.73) | 5.33 (5.03-5.65) | 8.09 (7.63-8.57) |

**C = 25 reproduces.** With the paper's crop the match is exact (3.41); with the released
code's labels it is 0.34 lower, inside the spread of random one-third test sets (2.85-3.35
just reaches it). So our reading of the data, labels, grid and cost model agrees with theirs.

**C = 50 and 75 cannot be reproduced under the stated protocol, and this does not depend on
our data.** Random search finds about (target cells) x (queries) / 30, and the number of
queries a distance budget buys depends only on the grid: about 7.6, 14.4 and 21.2 queries for
C = 25, 50, 75 (5 x 6 grid, first query free). ANT must therefore grow about 2.8x from C = 25 to
C = 75 (3.0-3.1x for other start rules); our runs give 2.79-3.14x, the paper's random search
1.33x. We could not find a reading of the paper or code that gives 1.33x. The released code
has no random-search script, so the cause cannot be checked; the authors could be asked.

**Consequences for us.**
- Use our own random-search numbers, computed with this script, as the reference for the VAS
  protocol; quote the paper's C = 50 / 75 random values only with this note.
- Do not repeat the paper's VAS-over-random gains at C = 50 / 75 as established. Under the
  stated protocol, random search would reach about 6-6.5 and 8.6-9.5, against VAS 7.49 and 9.88.
  This is a statement about the published random baseline, not a claim that VAS is weak.
- The check validates the protocol understanding; our own environment (paid MR/HR tiers,
  vessels, 256 px tiles) is a different task and is not compared number-for-number with VAS.
