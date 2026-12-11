"""Small synthetic data base for tests: regions of several grid sizes, 5 folds,
one augmentation variant and one DOTA cross-dataset region."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRIDS = [(6, 6), (9, 7), (12, 12), (4, 5), (8, 8), (10, 11), (5, 9), (7, 7), (11, 12), (6, 10)]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("proc")
    rng = np.random.default_rng(0)
    regions, tiles = [], []

    def add(rid, h, w, fold, split, variant=0, dataset="xview", src=None):
        n = h * w
        y = np.zeros(n, np.int8)
        y[rng.choice(n, size=max(3, n // 8), replace=False)] = 1
        regions.append(dict(region_id=rid, source_image=src or f"{dataset}/{rid}", dataset=dataset, split=split,
                            grid_h=h, grid_w=w, n_tiles=n, n_target_tiles=int(y.sum()), fold=fold, variant=variant))
        for t in range(n):
            tiles.append(dict(region_id=rid, tile_id=t, row=t // w, col=t % w, y_present=int(y[t]),
                              y_count=int(y[t]) * int(rng.integers(1, 4)), px_y0=0, px_x0=0))

    for i, (h, w) in enumerate(GRIDS):
        add(f"r{i}", h, w, fold=i % 5, split="x")
    add("r0_v1", 6, 6, fold=0, split="x", variant=1, src="xview/r0")
    add("d0", 7, 9, fold=0, split="test_crossdata", dataset="dota")
    pd.DataFrame(regions).to_parquet(d / "regions.parquet", index=False)
    pd.DataFrame(tiles).to_parquet(d / "tiles.parquet", index=False)
    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml"))
    cfg["paths"] = {"processed": str(d), "episodes": str(d / "episodes"), "results": str(d / "results")}
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return d


@pytest.fixture
def cfg_path(data_dir):
    return str(data_dir / "cfg.yaml")
