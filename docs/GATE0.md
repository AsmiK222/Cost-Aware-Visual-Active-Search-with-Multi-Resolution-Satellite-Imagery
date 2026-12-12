# Gate 0: novelty check (P1's angle) and visual active search protocol

Searched 11 December 2026 by P1, with web search over arXiv, CVF, AAMAS, NSF-PAR and
related pages. **Limitation:** Google Scholar's "Cited by" list was not checked directly.
Someone should still open it for the WACV paper and skim titles from 2024 to 2026.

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
| Nonmyopic multifidelity active search, ICML 2021 (Nguyen, Modiri, Garnett) | yes | yes (fidelity) | yes | Bayesian policy, not learned from images | non-visual; our key baseline |

**What we can still claim:** a learned, budget-aware value of information for paid
resolution upgrades, inside a sequential visual search with a multi-fidelity belief, on
satellite tiles. **What we must not claim:** that resolution-aware or cost-aware
geospatial search is new (GeoDIVE, Uzkent et al. and the scale-aware paper all do parts of
it), or that learning *where to zoom* with RL on remote-sensing imagery is new (GeoEyes,
ZoomEarth, GeoVista).

**Caveats (agreed with P2):** the claim rests on the combination (sequential search for many
targets + paid imagery tiers + learned VOI + multi-fidelity belief), not on any one part; and
the Google Scholar "Cited by" list has not yet been checked by hand.

**Action for the write-up:** add GeoDIVE and Cost-Aware Diffusion Active Search to the
related-work table (columns: sequential, budgeted, multi-resolution, learned, spatial,
visual). GeoDIVE's "learned optimistic value below each tile" is conceptually close to our
VOI module; the difference is what is being paid for (compute versus imagery) and that we
learn a policy with RL over a fused multi-fidelity belief.

## Visual active search (WACV 2024) protocol, for the week 5 reproduction check

| Item | Their setting | Ours |
|---|---|---|
| Grid | Large image split into N non-overlapping cells; default N = 36 cells of 200 x 200 px; on xView N in {30, 48, 99} | up to 12 x 12 tiles of 256 px |
| Query | Inspects one cell and reveals the true binary label; utility 1 per cell with a target | paid MR/HR looks; found only at HR |
| Budget | C in {25, 50, 75} on xView | fraction of the cost of buying HR everywhere |
| Query cost | unit cost, or (in the main results) Manhattan distance between cells | MR 1, HR 4 |
| Metric | ANT, average number of targets found | AUSC, success, cost per target |
| Data | xView (about 3,000 px images; classes small car and building); DOTA rescaled to 1,200 x 1,200 | xView vessels; DOTA ships at native GSD |
| Split | xView 67 % train, 33 % test | 5 folds by image |
| Baselines | random search, greedy classification, greedy selection (Uzkent and Ermon), active learning, conventional active search | Random, OneShotTopK, ThresholdRule, GreedyVOI, multifidelity active search, HR-only PPO |
| Code | github.com/anindyasarkarIITH/VAS | |

Reported random-search ANT on xView small car: N = 30, C = 25/50/75: 3.41/3.95/4.52; N = 48: 3.20/3.66/4.11.
VAS: N = 30: 4.61/7.49/9.88; N = 48: 4.56/7.45/9.63.

**Reproduction plan (week 5):** reproduce their **random search** ANT for xView small car,
N = 30, with their grid and cost model, using their released code or a re-implementation
of the grid. Their policy (VAS) is a stretch goal. Because their main results use distance
costs, first confirm in their code which cost model the table uses.
