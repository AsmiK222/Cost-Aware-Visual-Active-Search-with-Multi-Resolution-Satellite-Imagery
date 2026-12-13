"""Evaluation runner: run a policy over regions x budgets x seeds and write results.

Writes (execution plan 5.9):
  results/{stage}/{experiment}/{policy}.csv          one row per episode
  results/{stage}/{experiment}/{policy}_curves.csv   mean found/T versus spend fraction, per budget
  results/{stage}/{experiment}/{policy}_summary.json  means with 95% CIs (bootstrap over source images)
  results/{stage}/{experiment}/success_vs_spend.png   all policies in the folder (if matplotlib is installed)
and optionally logged episodes under episodes/{policy}/.

Usage (from the project folder):
  python -m src.eval.runner --policy random --split val
  python -m src.eval.runner --policy lr_greedy --split val
  python -m src.eval.runner --policy oracle --split val
  python -m src.eval.runner --policy random --split test_crossdata --log-episodes 3
  python -m src.eval.runner --policy random --split test_crossdata test_crossdata_excluded   # all DOTA (sensitivity)
"""
import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd

from src.belief.naive import NaiveBelief
from src.env.search_env import SearchEnv, load_config
from src.eval.metrics import SPEND_GRID, curve_on_grid, episode_metrics
from src.eval.logger import EpisodeLogger
from src.eval.stats import bootstrap_ci
from src.policies.random_policy import RandomPolicy
from src.policies.reference import LRGreedyPolicy, OraclePolicy

POLICIES = {"random": lambda env, seed: RandomPolicy(seed),
            "lr_greedy": lambda env, seed: LRGreedyPolicy(),
            "oracle": lambda env, seed: OraclePolicy(env)}


def run_episode(env, policy, belief, region_id, budget_fraction, seed, logger_root=None, policy_name="policy"):
    obs, info = env.reset(region_id=region_id, budget_fraction=budget_fraction, seed=seed)
    belief.reset(obs["grid_shape"], obs["lr_score"])
    policy.reset(obs, info["budget"])
    log = (EpisodeLogger(policy_name, region_id, budget_fraction, seed, env.strength, obs["grid_shape"],
                         info["budget"], info["n_targets"]) if logger_root else None)
    spent_s, found_s, hr_buys, hr_hits = [], [], 0, 0
    terminated = False
    while not terminated:
        act = policy.act(obs, belief.maps())
        if act is None:
            break
        obs, r, terminated, _, info = env.step(act)
        last = info["last"]
        belief.update(last["tile"], last["tier"], last["score"])
        spent_s.append(info["spent"])
        found_s.append(info["n_found"])
        if last["tier"] == "HR":
            hr_buys += 1
            hr_hits += int(last["hit"])
        if log:
            p, u = belief.maps()
            log.log_step(info["step"], last, info["spent"], p, u)
    m = episode_metrics(spent_s, found_s, info["budget"], info["n_targets"], hr_buys, hr_hits)
    m.update(steps=len(spent_s), hr_buys=hr_buys, mr_buys=len(spent_s) - hr_buys)
    curve = curve_on_grid(spent_s, found_s, info["budget"], info["n_targets"])
    if log:
        log.save(logger_root)
    return m, curve


def summarize(df, keys=("budget_fraction",)):
    out = {}
    for key, sub in df.groupby(list(keys)):
        key = key if isinstance(key, tuple) else (key,)
        name = "|".join(str(k) for k in key)
        row = {"n_episodes": len(sub), "n_regions": sub["region_id"].nunique(),
               "n_images": sub["source_image"].nunique()}
        for col in ("ausc", "success", "cost_per_target", "upgrade_precision"):
            v = sub[[col, "source_image"]].dropna()
            if v["source_image"].nunique() >= 2:
                m, lo, hi = bootstrap_ci(v[col], v["source_image"], n_boot=2000)
                row[col] = {"mean": round(m, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
            else:
                row[col] = {"mean": float(v[col].mean()) if len(v) else None, "ci_low": None, "ci_high": None}
        out[name] = row
    return out


def plot_folder(folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return None
    files = sorted(pathlib.Path(folder).glob("*_curves.csv"))
    if not files:
        return None
    budgets = sorted(pd.read_csv(files[0])["budget_fraction"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(4 * len(budgets), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for f in files:
        c = pd.read_csv(f)
        pol = f.stem.replace("_curves", "")
        for ax, b in zip(axes, budgets):
            s = c[c["budget_fraction"] == b]
            ax.plot(s["spend_fraction"], s["found_frac"], label=pol)
    for ax, b in zip(axes, budgets):
        ax.set_title(f"budget {int(b * 100)}%")
        ax.set_xlabel("fraction of budget spent")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("targets found / total")
    axes[-1].legend()
    fig.tight_layout()
    out = pathlib.Path(folder) / "success_vs_spend.png"
    fig.savefig(out, dpi=130)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="random")
    ap.add_argument("--split", nargs="+", default=["val"], help="one or more splits; several are pooled")
    ap.add_argument("--test-fold", type=int, default=None)
    ap.add_argument("--budgets", type=float, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--stage", default="stage1")
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--max-regions", type=int, default=None, help="quick runs")
    ap.add_argument("--log-episodes", type=int, default=0, help="log the first K episodes to episodes/")
    a = ap.parse_args()

    cfg = load_config(a.config)
    split = a.split[0] if len(a.split) == 1 else a.split
    env = SearchEnv(a.config, split=split, test_fold=a.test_fold, variants=False, augment=False)
    budgets = a.budgets or cfg["budget_fractions"]
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    regions = env.region_ids[: a.max_regions] if a.max_regions else env.region_ids
    exp = a.experiment or f"{env.split}_fold{env.test_fold}"
    out = pathlib.Path(cfg["paths"]["results"]) / a.stage / exp
    out.mkdir(parents=True, exist_ok=True)

    rows, curves, t0, n_logged = [], [], time.time(), 0
    for rid in regions:
        reg = env.regions[rid]
        for b in budgets:
            for seed in seeds:
                pol = POLICIES[a.policy](env, seed)
                log_root = cfg["paths"]["episodes"] if n_logged < a.log_episodes else None
                n_logged += bool(log_root)
                m, curve = run_episode(env, pol, NaiveBelief(), rid, b, seed, log_root, a.policy)
                rows.append(dict(region_id=rid, budget_fraction=b, seed=seed, **m,
                                 dataset=reg["dataset"], source_image=reg["source_image"], split=reg["split"]))
                curves.append((b, curve))
    df = pd.DataFrame(rows)
    cols = ["region_id", "budget_fraction", "seed", "spent", "found", "ausc", "cost_per_target", "upgrade_precision"]
    df = df[cols + [c for c in df.columns if c not in cols]]
    df.to_csv(out / f"{a.policy}.csv", index=False)

    cdf = []
    for b in budgets:
        mean = np.mean([c for bb, c in curves if bb == b], axis=0)
        cdf += [dict(budget_fraction=b, spend_fraction=float(g), found_frac=float(v)) for g, v in zip(SPEND_GRID, mean)]
    pd.DataFrame(cdf).to_csv(out / f"{a.policy}_curves.csv", index=False)

    summary = {"policy": a.policy, "split": env.split, "test_fold": env.test_fold, "budgets": budgets, "seeds": seeds,
               "by_budget": summarize(df), "by_dataset_budget": summarize(df, ("dataset", "budget_fraction")),
               "by_split_budget": summarize(df, ("split", "budget_fraction")),
               "ci_note": "95% bootstrap over source images"}
    (out / f"{a.policy}_summary.json").write_text(json.dumps(summary, indent=2))
    png = plot_folder(out)

    print(f"{a.policy} on {env.split} (test fold {env.test_fold}): {len(df)} episodes, {len(regions)} regions, "
          f"{time.time() - t0:.1f} s")
    for b, row in summary["by_budget"].items():
        au = row["ausc"]
        print(f"  budget {float(b):.2f}: AUSC {au['mean']:.3f} [{au['ci_low']}, {au['ci_high']}]  "
              f"success {row['success']['mean']:.3f}  upgrade precision {row['upgrade_precision']['mean']}")
    print(f"written: {out}" + (f" | plot {png}" if png else ""))


if __name__ == "__main__":
    main()
