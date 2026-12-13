import sys

import numpy as np
import pytest
from PIL import Image

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import regionlib as rl  # noqa: E402
import tilelib as tl  # noqa: E402


def sq(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


# ------------------------------------------------------------------ clipping and fragments
def test_clip_known_areas():
    assert rl.polygon_area(rl.clip_to_rect(sq(0, 0, 10, 10), 5, 5, 20, 20)) == pytest.approx(25)
    assert rl.polygon_area(rl.clip_to_rect(sq(0, 0, 10, 10), -5, -5, 20, 20)) == pytest.approx(100)
    assert len(rl.clip_to_rect(sq(0, 0, 10, 10), 20, 20, 30, 30)) == 0
    diamond = np.array([[5, 0], [10, 5], [5, 10], [0, 5]], float)  # area 50, rotated box
    assert rl.polygon_area(rl.clip_to_rect(diamond, 0, 0, 5, 10)) == pytest.approx(25)


def test_partial_map_marks_fragments_not_centre_tile():
    # box 100 x 20 px centred in tile (0,0) [tile 256]; it spills 30 % into tile (0,1)
    box = sq(186, 100, 286, 120)
    pm = rl.partial_map([box], 1.0, 256, 0, 0, 3, 3)
    assert (0, 0) not in pm                       # centre tile is not a fragment
    assert pm[(0, 1)] == pytest.approx(0.30)
    assert rl.PARTIAL_MIN <= pm[(0, 1)]


def test_partial_map_respects_scale_and_offset():
    box = sq(186, 100, 286, 120)
    pm = rl.partial_map([box], 0.5, 256, 0, 0, 3, 3)  # halved: fully inside tile (0,0)
    assert pm == {}
    pm = rl.partial_map([box], 1.0, 256, 0, 128, 3, 3)  # grid shifted right by 128 px
    assert all(v < 1 for v in pm.values())


def test_build_regions_adds_partial_columns():
    polys = [sq(200 + 300 * i, 200, 330 + 300 * i, 230) for i in range(6)]  # boxes straddle tile borders
    cen = np.array([p.mean(0) for p in polys])
    im = rl.SrcImage("xview", "xview/a.tif", "a.tif", 2048, 2048, 0.3, "WV3", cen, polys)
    regs, tiles = rl.build_regions([(im, 1.0, 0.3)], grid=8, rule=rl.Rule(1, 1.0))
    t = {(d["row"], d["col"]): d for d in tiles}
    assert t[(0, 1)]["y_present"] == 1 and t[(0, 0)]["y_partial"] == 1
    assert all("partial_frac" in d and "y_partial" in d for d in tiles)


# ------------------------------------------------------------------ folds, exclusions, geometry id
def test_assign_folds_all_keeps_region_folds_and_covers_all_images():
    regs = [dict(dataset="xview", source_image=f"xview/{i}", variant=0) for i in range(20)]
    base = rl.assign_folds(regs)
    all_keys = [f"xview/{i}" for i in range(100)]
    full = rl.assign_folds_all(regs, all_keys)
    assert all(full[k] == base[k] for k in base)
    assert set(full) == set(all_keys)
    counts = np.bincount([full[k] for k in all_keys], minlength=5)
    assert counts.max() - counts.min() <= 1


def test_exclusions_drop_images():
    im = rl.SrcImage("dota", "dota/P1", "p.png", 1000, 1000, 0.2, "GoogleEarth")
    kept, dropped = rl.resolve_gsd([im], exclude={"dota/P1"})
    assert kept == [] and dropped == {"excluded": 1}


def test_down_to_never_upsamples():
    fine = rl.SrcImage("dota", "dota/F", "f.png", 1000, 1000, 0.15, "GoogleEarth")
    coarse = rl.SrcImage("dota", "dota/C", "c.png", 1000, 1000, 0.45, "GoogleEarth")
    kept, _ = rl.resolve_gsd([fine, coarse], gsd_max=0.5, mode="down_to")
    sc = {k.key: s for k, s, _ in kept}
    assert sc["dota/F"] == pytest.approx(0.5) and sc["dota/C"] == 1.0


def test_geometry_id_changes_with_settings():
    a = rl.geometry_id(tile=256, mode="native")
    assert a == rl.geometry_id(mode="native", tile=256)
    assert a != rl.geometry_id(tile=256, mode="down_to")


# ------------------------------------------------------------------ image measures
def _scene(seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256]
    a = np.clip(110 + 50 * np.sin(x / 7) * np.cos(y / 11) + rng.normal(0, 10, (256, 256)), 0, 255)
    return Image.fromarray(np.stack([a] * 3, -1).astype(np.uint8))


def test_hf_ratio_detects_enlargement():
    crisp = _scene()
    up = crisp.resize((64, 64), Image.Resampling.BOX).resize((256, 256), Image.Resampling.BICUBIC)
    assert tl.hf_ratio(up) < 0.05 * tl.hf_ratio(crisp)


def test_frac_black_and_mostly_black_tile():
    a = np.asarray(_scene()).copy()
    a[:, :64] = 0
    im = Image.fromarray(a)
    assert tl.frac_black(im) == pytest.approx(0.25, abs=0.01)
    a[:, :240] = 0
    assert np.isnan(tl.hf_ratio(Image.fromarray(a)))


def test_region_key_round_trip():
    assert tl.region_key("xview_123_v0_r0_c0") == ("xview", "xview/123.tif")
    assert tl.region_key("dota_P1387_v0_r0_c12") == ("dota", "dota/P1387")


# ------------------------------------------------------------------ enlargement estimate (rule v3, measure B)
def _natural(n=768, seed=1):
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1
    g = np.real(np.fft.ifft2((rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / r))
    g = (g - g.mean()) / g.std() * 25 + 110 + rng.normal(0, 2, (n, n))
    return Image.fromarray(np.stack([g] * 3, -1).clip(0, 255).astype(np.uint8))


def _k(img):
    n = img.width
    psd = np.nanmean([tl.radial_psd(img.crop((x, y, x + 256, y + 256)))
                      for x in range(0, n, 256) for y in range(0, n, 256)], axis=0)
    return tl.enlargement_from_sigma(tl.blur_fit(psd)["sigma"])


def test_enlargement_sharp_vs_enlarged():
    img = _natural()
    up3 = img.resize((256, 256), Image.Resampling.BOX).resize((768, 768), Image.Resampling.BICUBIC)
    assert _k(img) < 2.0
    assert _k(up3) >= 2.0


def test_enlargement_cannot_judge_pure_noise():
    rng = np.random.default_rng(0)
    g = np.full((768, 768), 60.0) + rng.normal(0, 2, (768, 768))
    img = Image.fromarray(np.stack([g] * 3, -1).clip(0, 255).astype(np.uint8))
    assert np.isnan(_k(img))


def test_radial_psd_ignores_tiles_with_black():
    a = np.asarray(_natural(256)).copy()
    a[:4] = 0
    assert np.isnan(tl.radial_psd(Image.fromarray(a))).all()
