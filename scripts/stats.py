"""Cluster bootstrap over source images.

Regions cut from the same source image are correlated, so we resample whole images,
not regions. Each resampled image contributes all of its rows (every region, seed and
budget it has). Paired comparisons resample the same images for both methods.

Typical use on a results CSV (one row per region x seed x budget):
    df = pd.read_csv("results/final/ppo_voi.csv").merge(regions[["region_id", "source_image"]])
    m, lo, hi = bootstrap_ci(df["ausc"], df["source_image"])
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _group_index(groups):
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    return codes, len(uniq)


def bootstrap_ci(values, groups, n_boot=10_000, alpha=0.05, seed=0):
    """Mean of `values` with a percentile CI from resampling `groups` with replacement.

    Returns (mean, low, high). The mean is the plain mean over all rows.
    """
    v = np.asarray(values, dtype=float)
    g, k = _group_index(groups)
    if k < 2:
        raise ValueError("need at least 2 groups (source images) to bootstrap")
    sums = np.bincount(g, weights=v, minlength=k)
    cnts = np.bincount(g, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    stats = sums[draws].sum(1) / cnts[draws].sum(1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a, b, groups, n_boot=10_000, alpha=0.05, seed=0):
    """CI for mean(a - b) where a and b are aligned rows (same region, seed and budget).

    Returns (mean_diff, low, high, frac_boot_above_zero).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m, lo, hi = bootstrap_ci(d, groups, n_boot, alpha, seed)
    # share of bootstrap means above zero (descriptive, not a p-value)
    g, k = _group_index(groups)
    sums = np.bincount(g, weights=d, minlength=k)
    cnts = np.bincount(g, minlength=k).astype(float)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    stats = sums[draws].sum(1) / cnts[draws].sum(1)
    return m, lo, hi, float((stats > 0).mean())


def summarize(df, value="ausc", by=("method",), group="source_image", **kw):
    """Table of mean and CI per method (and per any extra columns, e.g. dataset or budget)."""
    rows = []
    for key, sub in df.groupby(list(by)):
        m, lo, hi = bootstrap_ci(sub[value], sub[group], **kw)
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key), mean=m, ci_low=lo, ci_high=hi,
                         n_images=sub[group].nunique(), n_rows=len(sub)))
    return pd.DataFrame(rows)
