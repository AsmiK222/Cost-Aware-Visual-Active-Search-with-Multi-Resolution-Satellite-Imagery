"""Shared logic for building search regions from xView and DOTA.

Decisions implemented here (see docs/CHANGELOG.md, 2026-12-09):
- DOTA is never upsampled. Tiers are defined relative to each image's native
  resolution (HR = native, MR = native / 4, LR = native / 8). Native GSD is recorded.
  Images with unknown GSD, or GSD coarser than gsd_max, are dropped.
  Optional mode "down_to": images finer than a target GSD are DOWNsampled to it
  (never up), so tile ground footprints match xView. Default is "native".
- Every region stores dataset, source, native and effective GSD, a strict-rule flag
  and a fold (5 folds by source image, stratified by dataset).
- Optional offset variants (grid shifted by part of a tile) for training augmentation.
  Variants inherit their image's fold, so they can never leak across folds.

Added 2026-12-11 (P2 requests, CHANGELOG (d)):
- Box polygons are kept, so each tile gets partial_frac (largest share of a vessel box
  whose centre lies in another tile) and y_partial (partial_frac >= PARTIAL_MIN).
- Exclusion list (e.g. the objective blur rule's DOTA drop list).
- assign_folds_all(): every kept xView image gets a fold, including images without
  regions; region images keep exactly the folds assign_folds() gives them.
- geometry_id(): hash of the settings that determine tile geometry, used to stop stale
  HR tiles being reused after a rebuild with different settings.
"""
from __future__ import annotations

import csv
import json
import pathlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

XVIEW_GSD = 0.3
XVIEW_SOURCE = "WorldView-3"


@dataclass
class SrcImage:
    dataset: str          # "xview" or "dota"
    key: str              # unique id, e.g. "xview/100.tif", "dota/P0001"
    file: str             # path to the image file
    height: int           # native pixels
    width: int
    gsd: float | None     # metres per pixel (None if unknown)
    source: str | None    # sensor or imagery source
    centres: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (N, 2) x, y native px
    polys: list = field(default_factory=list)  # vessel box polygons, each (k, 2) native px (all boxes)


@dataclass(frozen=True)
class Rule:
    min_pos: int
    max_frac: float

    def ok(self, pos: int, n: int) -> bool:
        return pos >= self.min_pos and pos / n <= self.max_frac


STRICT = Rule(5, 0.30)
RELAXED = Rule(3, 0.40)
PARTIAL_MIN = 0.10  # a tile "holds a fragment" if it contains >= 10 % of a box centred elsewhere


# ---------------------------------------------------------------- loaders
def _image_size(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        return im.height, im.width


def load_xview(root, vessel_ids, sizes_csv=None):
    """root holds train_images/ (any nesting) and **/xView_train.geojson."""
    root = pathlib.Path(root)
    files = {p.name: p for p in root.glob("train_images/**/*.tif")}
    sizes = {}
    if sizes_csv and pathlib.Path(sizes_csv).exists():
        with open(sizes_csv) as fh:
            for r in csv.DictReader(fh):
                sizes[r["image_id"]] = (int(r["height"]), int(r["width"]))
    gj = next(root.glob("**/xView_train.geojson"))
    centres = defaultdict(list)
    polys = defaultdict(list)
    dropped = 0
    for f in json.load(open(gj))["features"]:
        p = f["properties"]
        if p["type_id"] not in vessel_ids:
            continue
        x0, y0, x1, y1 = map(int, p["bounds_imcoords"].split(","))
        if x1 <= x0 or y1 <= y0:
            dropped += 1
            continue
        centres[p["image_id"]].append(((x0 + x1) / 2, (y0 + y1) / 2))
        polys[p["image_id"]].append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    out = []
    for name, path in sorted(files.items()):
        h, w = sizes.get(name) or _image_size(path)
        c = np.array(centres.get(name, []), dtype=float).reshape(-1, 2)
        c = c[(c[:, 0] >= 0) & (c[:, 0] < w) & (c[:, 1] >= 0) & (c[:, 1] < h)]
        out.append(SrcImage("xview", f"xview/{name}", str(path), h, w, XVIEW_GSD, XVIEW_SOURCE, c,
                            polys.get(name, [])))
    meta = {"images": len(out), "zero_area_boxes_dropped": dropped,
            "label_ids_without_image": len(set(centres) - set(files))}
    return out, meta


def _parse_dota_label(path, class_name):
    source, gsd, pts, polys = None, None, [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("imagesource:"):
            v = s.split(":", 1)[1].strip()
            source = v if v and v.lower() not in ("none", "null") else None
            continue
        if low.startswith("gsd:"):
            v = s.split(":", 1)[1].strip()
            try:
                gsd = float(v)
                if not np.isfinite(gsd) or gsd <= 0:
                    gsd = None
            except ValueError:
                gsd = None
            continue
        parts = s.split()
        if len(parts) >= 9 and parts[8] == class_name:
            xy = np.array(parts[:8], dtype=float).reshape(4, 2)
            pts.append(xy.mean(axis=0))
            polys.append(xy)
    return source, gsd, np.array(pts, dtype=float).reshape(-1, 2), polys


def load_dota(root, class_name="ship", splits=("train", "val")):
    """root holds {train,val}/images/*.png and {train,val}/labelTxt/*.txt (official v1.0)."""
    root = pathlib.Path(root)
    out = []
    meta = defaultdict(int)
    for sp in splits:
        lab_dir, img_dir = root / sp / "labelTxt", root / sp / "images"
        if not lab_dir.exists():
            continue
        for lab in sorted(lab_dir.glob("*.txt")):
            img = next((p for p in (img_dir / f"{lab.stem}{e}" for e in (".png", ".jpg", ".tif")) if p.exists()), None)
            if img is None:
                meta["label_without_image"] += 1
                continue
            source, gsd, c, pl = _parse_dota_label(lab, class_name)
            h, w = _image_size(img)
            meta["images"] += 1
            meta["missing_gsd"] += gsd is None
            meta["missing_source"] += source is None
            out.append(SrcImage("dota", f"dota/{lab.stem}", str(img), h, w, gsd, source, c, pl))
    if not out:
        raise SystemExit(f"No DOTA images found under {root}. Expected {root}/train/images/*.png and "
                         f"{root}/train/labelTxt/*.txt (same for val). Download DOTA first, or drop --dota.")
    return out, dict(meta)


# ---------------------------------------------------------------- resolution policy
def resolve_gsd(images, gsd_max=0.5, mode="native", target=XVIEW_GSD, gsd_min=0.05, exclude=()):
    """Returns kept images as (img, scale, eff_gsd). scale <= 1 always (never upsample).
    exclude: image keys to drop (e.g. 'dota/P1427'), counted as 'excluded'."""
    kept, dropped = [], defaultdict(int)
    exclude = set(exclude)
    for im in images:
        if im.key in exclude:
            dropped["excluded"] += 1
            continue
        if im.dataset == "xview":
            kept.append((im, 1.0, im.gsd))
            continue
        if im.gsd is None:
            dropped["unknown_gsd"] += 1
            continue
        if im.gsd < gsd_min:  # e.g. a header value of 0.00: treat as unreliable
            dropped["implausible_gsd"] += 1
            continue
        if im.gsd > gsd_max:
            dropped["coarse_gsd"] += 1
            continue
        if mode == "down_to" and im.gsd < target:
            s = im.gsd / target
            kept.append((im, s, target))
        else:
            kept.append((im, 1.0, im.gsd))
    return kept, dict(dropped)


# ---------------------------------------------------------------- regions
def build_regions(kept, tile=256, grid=12, rule=RELAXED, strict=STRICT, min_grid=4,
                  offsets=((0, 0),), stride_frac=1.0):
    """Cut each image into windows of up to grid x grid tiles and keep those passing `rule`.

    offsets: pixel shifts (dy, dx) of the tile grid. Variant 0 = (0, 0) is the canonical
    region used for evaluation; others are training augmentation.
    Returns (regions, tiles) as lists of dicts.
    """
    regions, tiles = [], []
    for im, scale, eff_gsd in kept:
        H, W = int(im.height * scale), int(im.width * scale)
        cen = im.centres * scale
        stem = im.key.split("/", 1)[1].rsplit(".", 1)[0]
        for v, (dy, dx) in enumerate(offsets):
            nr, nc = (H - dy) // tile, (W - dx) // tile
            gh, gw = min(grid, nr), min(grid, nc)
            if gh < min_grid or gw < min_grid:
                continue
            counts = defaultdict(int)
            for x, y in cen:
                if x >= dx and y >= dy:
                    counts[(int((y - dy) // tile), int((x - dx) // tile))] += 1
            partial = None  # computed lazily, only if a region qualifies
            sr, sc = max(1, int(gh * stride_frac)), max(1, int(gw * stride_frac))
            for r0 in range(0, nr - gh + 1, sr):
                for c0 in range(0, nc - gw + 1, sc):
                    cells = [(r0 + i, c0 + j) for i in range(gh) for j in range(gw)]
                    pos = sum(1 for rc in cells if counts.get(rc, 0) > 0)
                    n = gh * gw
                    if not rule.ok(pos, n):
                        continue
                    rid = f"{im.dataset}_{stem}_v{v}_r{r0}_c{c0}"
                    if partial is None:
                        partial = partial_map(im.polys, scale, tile, dy, dx, nr, nc)
                    regions.append(dict(
                        region_id=rid, dataset=im.dataset, source_image=im.key, image_file=im.file,
                        source=im.source or "unknown", gsd_native=im.gsd, gsd_effective=eff_gsd,
                        scale=scale, variant=v, offset_y=dy, offset_x=dx, grid_h=gh, grid_w=gw,
                        row0=r0, col0=c0, n_tiles=n, n_target_tiles=pos,
                        strict=bool(strict.ok(pos, n)), tile_ground_m=round(tile * eff_gsd, 2)))
                    for t, (r, c) in enumerate(cells):
                        k = counts.get((r, c), 0)
                        pf = round(float(partial.get((r, c), 0.0)), 4)
                        tiles.append(dict(region_id=rid, tile_id=t, row=r - r0, col=c - c0,
                                          y_present=int(k > 0), y_count=int(k),
                                          partial_frac=pf, y_partial=int(pf >= PARTIAL_MIN),
                                          px_y0=dy + r * tile, px_x0=dx + c * tile))
    return regions, tiles


# ---------------------------------------------------------------- box fragments
def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_to_rect(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clip of a polygon to an axis-aligned rectangle."""
    pts = [tuple(v) for v in poly]
    for edge in range(4):
        if not pts:
            break
        inside = [lambda p: p[0] >= x0, lambda p: p[0] <= x1, lambda p: p[1] >= y0, lambda p: p[1] <= y1][edge]

        def cut(p, q, edge=edge):
            (px, py), (qx, qy) = p, q
            if edge < 2:
                xe = x0 if edge == 0 else x1
                t = (xe - px) / (qx - px)
                return (xe, py + t * (qy - py))
            ye = y0 if edge == 2 else y1
            t = (ye - py) / (qy - py)
            return (px + t * (qx - px), ye)

        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
        pts = out
    return np.array(pts, float).reshape(-1, 2)


def partial_map(polys, scale, tile, dy, dx, nr, nc):
    """{(row, col): largest fraction of any box inside that tile, for boxes whose centre
    lies in a different tile (or outside the image)}. Grid starts at pixel offset (dy, dx)."""
    out = {}
    for q in polys:
        e = q * scale - np.array([dx, dy], float)
        area = polygon_area(e)
        if area <= 0:
            continue
        cx, cy = e.mean(axis=0)
        centre = (int(cy // tile), int(cx // tile)) if cx >= 0 and cy >= 0 else None
        r_lo, r_hi = max(0, int(e[:, 1].min() // tile)), min(nr - 1, int(e[:, 1].max() // tile))
        c_lo, c_hi = max(0, int(e[:, 0].min() // tile)), min(nc - 1, int(e[:, 0].max() // tile))
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                if (r, c) == centre:
                    continue
                clipped = clip_to_rect(e, c * tile, r * tile, (c + 1) * tile, (r + 1) * tile)
                if len(clipped) >= 3:
                    f = polygon_area(clipped) / area
                    if f > out.get((r, c), 0.0):
                        out[(r, c)] = f
    return out


def geometry_id(**settings):
    """Short hash of the settings that fix region and tile geometry (not exclusions or folds)."""
    import hashlib
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- folds
def assign_folds(regions, k=5, seed=13):
    """Balanced k folds by source image, stratified by dataset.

    Within each dataset, images are shuffled with `seed`, ordered by number of canonical
    regions (largest first) and greedily given to the fold with the fewest regions.
    Returns {source_image: fold}.
    """
    rng = np.random.default_rng(seed)
    by_ds = defaultdict(lambda: defaultdict(int))
    for r in regions:
        if r["variant"] == 0:
            by_ds[r["dataset"]][r["source_image"]] += 1
        else:
            by_ds[r["dataset"]].setdefault(r["source_image"], 0)
    fold_of = {}
    for ds in sorted(by_ds):
        imgs = sorted(by_ds[ds].items())
        order = rng.permutation(len(imgs))
        imgs = sorted((imgs[i] for i in order), key=lambda t: -t[1])  # stable after shuffle
        load = np.zeros(k)
        nimg = np.zeros(k)
        for key, cnt in imgs:
            f = int(np.lexsort((np.arange(k), nimg, load))[0])
            fold_of[key] = f
            load[f] += cnt
            nimg[f] += 1
    return fold_of


def assign_folds_all(regions, all_keys, k=5, seed=13):
    """Like assign_folds(), then also gives every other image in `all_keys` (e.g. all kept
    xView images) a fold. Images with regions keep exactly their assign_folds() fold.
    Remaining images are shuffled (seed + 1) and placed in the fold with the fewest images
    of their dataset. Returns {source_image: fold}."""
    fold_of = assign_folds(regions, k, seed)
    rng = np.random.default_rng(seed + 1)
    rest = defaultdict(list)
    for key in sorted(set(all_keys) - set(fold_of)):
        rest[key.split("/", 1)[0]].append(key)
    for ds in sorted(rest):
        nimg = np.zeros(k)
        for key, f in fold_of.items():
            if key.split("/", 1)[0] == ds:
                nimg[f] += 1
        keys = rest[ds]
        for i in rng.permutation(len(keys)):
            f = int(np.lexsort((np.arange(k), nimg))[0])
            fold_of[keys[i]] = f
            nimg[f] += 1
    return fold_of


def split_for(fold, test_fold=0, k=5):
    """Default split: test = test_fold, val = next fold, train = the rest."""
    if fold == test_fold:
        return "test"
    if fold == (test_fold + 1) % k:
        return "val"
    return "train"
