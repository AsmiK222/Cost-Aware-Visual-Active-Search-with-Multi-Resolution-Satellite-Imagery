import copy

import numpy as np
import pytest
import yaml

from src.data.degrade import (degrade, load_params, output_size, params_hash, scene_seed_for, sharpness,
                              tier_factor, tile_seed)
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def params():
    return load_params(ROOT / "configs" / "degradation.yaml", check_hash=False)


@pytest.fixture(scope="module")
def tile():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:256, 0:256]
    base = 120 + 60 * np.sin(x / 9.0) * np.cos(y / 13.0)
    img = np.stack([base, base * 0.9, base * 0.8], -1) + rng.normal(0, 8, (256, 256, 3))
    img[100:116, 60:140] = 245  # a "ship"
    return np.clip(img, 0, 255).astype(np.uint8)


def run(tile, params, tier="LR", s=1.0, seed=None, **kw):
    seed = tile_seed("r0", 5, tier, s) if seed is None else seed
    return degrade(tile, tier, s, seed, params=params, scene_seed=scene_seed_for("r0"), **kw)


def test_shapes_native(tile, params):
    assert run(tile, params, "MR").shape == (64, 64, 3)
    assert run(tile, params, "LR").shape == (32, 32, 3)
    assert run(tile, params, "HR").shape == (256, 256, 3)


def test_shapes_fixed(tile, params):
    p = copy.deepcopy(params)
    p["tier_mode"] = "fixed"
    assert run(tile, p, "LR", gsd_native=0.3).shape == (32, 32, 3)       # xView: same as native
    assert tier_factor("LR", p, 0.18) == pytest.approx(2.4 / 0.18)        # finer DOTA: stronger downsampling
    assert run(tile, p, "LR", gsd_native=0.18).shape[0] == output_size(256, 2.4 / 0.18)
    assert tier_factor("MR", p, 2.0) == 1.0                                # never upsample


def test_deterministic_and_seed_dependent(tile, params):
    a, b = run(tile, params), run(tile, params)
    assert np.array_equal(a, b) and a.dtype == np.uint8
    c = run(tile, params, seed=tile_seed("r0", 6, "LR", 1.0))
    assert not np.array_equal(a, c)


def test_range(tile, params):
    for fam in ("gaussian", "motion_jpeg"):
        for s in (1.0, 2.0):
            x = run(tile, params, "MR", s, family=fam)
            assert x.min() >= 0 and x.max() <= 255


def test_stronger_is_blurrier(tile, params):
    p = copy.deepcopy(params)
    p["gaussian"]["noise_additive_var"] = 0.0   # isolate blur from noise
    p["gaussian"]["noise_signal_coeff"] = 0.0
    sh = [sharpness(run(tile, p, "MR", s)) for s in (1.0, 1.5, 2.0)]
    assert sh[0] > sh[1] > sh[2]


def test_lr_blurrier_than_mr_when_enlarged(tile, params):
    from PIL import Image
    up = lambda a: np.asarray(Image.fromarray(a).resize((256, 256), Image.Resampling.BILINEAR))
    assert sharpness(up(run(tile, params, "MR"))) > sharpness(up(run(tile, params, "LR")))


def test_scene_gain_shared_within_region(tile, params):
    p = copy.deepcopy(params)
    for k in ("noise_additive_var", "noise_signal_coeff"):
        p["gaussian"][k] = 0.0
    a = degrade(tile, "LR", 1.0, tile_seed("r0", 1, "LR", 1.0), params=p, scene_seed=scene_seed_for("r0"))
    b = degrade(tile, "LR", 1.0, tile_seed("r0", 2, "LR", 1.0), params=p, scene_seed=scene_seed_for("r0"))
    c = degrade(tile, "LR", 1.0, tile_seed("r0", 1, "LR", 1.0), params=p, scene_seed=scene_seed_for("r9"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_hash_and_freeze_check(params, tmp_path):
    h = params_hash(params)
    p2 = copy.deepcopy(params)
    p2["gaussian"]["blur_ratio"] = 1.2
    assert params_hash(p2) != h
    f = tmp_path / "d.yaml"
    p3 = copy.deepcopy(params)
    p3["version_hash"] = h
    p3["gaussian"]["blur_ratio"] = 1.3  # edited after freezing
    f.write_text(yaml.safe_dump(p3))
    with pytest.raises(ValueError):
        load_params(f)
