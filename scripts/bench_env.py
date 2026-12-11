"""Speed benchmark for SearchEnv (Stage 1 acceptance: at least 20,000 steps per second for
the bare environment on one CPU core). Prints steps/s for the bare env and with the
NaiveBelief + Random policy loop the runner uses.

Usage (from the project folder):
    python scripts/bench_env.py --split val --seconds 10
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.belief.naive import NaiveBelief  # noqa: E402
from src.env.search_env import SearchEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seconds", type=float, default=10)
    a = ap.parse_args()
    env = SearchEnv(a.config, split=a.split, variants=False)
    rng = np.random.default_rng(0)
    budgets = env.cfg["budget_fractions"]

    for label, use_belief in (("bare env, random valid actions", False), ("env + NaiveBelief (runner loop)", True)):
        steps = eps = 0
        t0 = time.perf_counter()
        bel = NaiveBelief()
        while time.perf_counter() - t0 < a.seconds / 2:
            obs, info = env.reset(budget_fraction=budgets[eps % len(budgets)], seed=eps)
            if use_belief:
                bel.reset(obs["grid_shape"], obs["lr_score"])
            term = False
            while not term:
                flat = np.flatnonzero(obs["action_mask"].reshape(-1))
                obs, r, term, _, info = env.step(int(flat[rng.integers(len(flat))]))
                if use_belief:
                    bel.update(info["last"]["tile"], info["last"]["tier"], info["last"]["score"])
                    bel.maps()
                steps += 1
            eps += 1
        dt = time.perf_counter() - t0
        print(f"{label:<34} {steps / dt:>9,.0f} steps/s | {eps / dt:>7,.1f} episodes/s | {steps / max(eps, 1):.1f} steps/episode")
    print("target: at least 20,000 steps/s for the bare env")


if __name__ == "__main__":
    main()
