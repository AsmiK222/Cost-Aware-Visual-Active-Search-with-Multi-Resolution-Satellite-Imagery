"""Helpers for reading source images, cropping tiles and loading vessel boxes.

Coordinates: regions.parquet / tiles.parquet store tile corners (px_y0, px_x0) in
*effective* pixels = native pixels x scale (scale is 1.0 in native mode, < 1 in down_to
mode). These helpers convert back to native pixels when cropping, so every tile is
`tile` x `tile` pixels at the region's effective resolution. Nothing is ever upsampled
except when scale < 1 is undone for display, which never happens here.
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None


def open_rgb(path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        if im.mode in ("I;16", "I;16B", "I"):
            a = np.asarray(im, dtype=np.float32)
            a = 255 * (a - a.min()) / max(1.0, a.max() - a.min())
            im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
        else:
            im = im.convert("RGB")
    return im


def crop_tile(img: Image.Image, px_y0: int, px_x0: int, scale: float, tile: int = 256) -> Image.Image:
    """Crop one tile. px_* are effective-resolution pixels; scale <= 1."""
    s = float(scale)
    x0, y0 = px_x0 / s, px_y0 / s
    size = tile / s
    box = (int(round(x0)), int(round(y0)), int(round(x0 + size)), int(round(y0 + size)))
    t = img.crop(box)
    if t.size != (tile, tile):
        t = t.resize((tile, tile), Image.Resampling.BOX)  # downsample only (s <= 1)
    return t


# ---------------------------------------------------------------- boxes as polygons (native px)
def xview_boxes(xview_root, vessel_ids, wanted_names):
    """{image_name: [4x2 polygon, ...]} for vessel boxes in the wanted xView images."""
    gj = next(pathlib.Path(xview_root).glob("**/xView_train.geojson"))
    out = defaultdict(list)
    wanted = set(wanted_names)
    for f in json.load(open(gj))["features"]:
        p = f["properties"]
        if p["image_id"] not in wanted or p["type_id"] not in vessel_ids:
            continue
        x0, y0, x1, y1 = map(int, p["bounds_imcoords"].split(","))
        if x1 <= x0 or y1 <= y0:
            continue
        out[p["image_id"]].append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    return out


def dota_boxes(image_file, class_name="ship"):
    """Ship polygons for one DOTA image, read from ../labelTxt/<stem>.txt."""
    p = pathlib.Path(image_file)
    lab = p.parent.parent / "labelTxt" / f"{p.stem}.txt"
    polys = []
    for line in open(lab, encoding="utf-8", errors="ignore"):
        parts = line.split()
        if len(parts) >= 9 and parts[8] == class_name:
            polys.append(np.array(parts[:8], float).reshape(4, 2))
    return polys


def boxes_for_images(images_df, xview_root, vessel_ids):
    """{source_image key: [polygons]} for the rows of images.parquet given."""
    out = {}
    xv = images_df[images_df["dataset"] == "xview"]
    if len(xv):
        names = [k.split("/", 1)[1] for k in xv["source_image"]]
        got = xview_boxes(xview_root, vessel_ids, names)
        for k in xv["source_image"]:
            out[k] = got.get(k.split("/", 1)[1], [])
    for _, r in images_df[images_df["dataset"] == "dota"].iterrows():
        out[r["source_image"]] = dota_boxes(r["file"])
    return out


def centres_in_tile(polys, px_y0, px_x0, scale, tile=256):
    """Count polygon centres inside the tile (effective coords), same rule as the labels."""
    n = 0
    for q in polys:
        cx, cy = q.mean(axis=0) * scale
        if px_x0 <= cx < px_x0 + tile and px_y0 <= cy < px_y0 + tile:
            n += 1
    return n


def draw_boxes(tile_img, polys, px_y0, px_x0, scale, color=(255, 40, 40)):
    """Draw polygons (native px) onto a tile image (effective px) and mark centres."""
    d = ImageDraw.Draw(tile_img)
    for q in polys:
        e = q * scale - np.array([px_x0, px_y0])
        if (e[:, 0].max() < 0 or e[:, 1].max() < 0 or e[:, 0].min() > tile_img.width
                or e[:, 1].min() > tile_img.height):
            continue
        d.polygon([tuple(v) for v in e], outline=color)
        cx, cy = e.mean(axis=0)
        d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], outline=(255, 255, 0), width=2)
    return tile_img


def label_strip(img, text, h=34, bg=(255, 255, 255), fg=(0, 0, 0)):
    """Return a copy of img with a text strip on top (multi-line ok)."""
    out = Image.new("RGB", (img.width, img.height + h), bg)
    out.paste(img, (0, h))
    ImageDraw.Draw(out).multiline_text((4, 2), text, fill=fg, spacing=1)
    return out


def grid(images, cols, pad=6, bg=(230, 230, 230)):
    if not images:
        return Image.new("RGB", (10, 10), bg)
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), bg)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        sheet.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return sheet
