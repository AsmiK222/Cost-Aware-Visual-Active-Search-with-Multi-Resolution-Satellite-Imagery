"""Episode metrics (execution plan 4.7, definitions fixed in docs/INTERFACE.md).

found(s): number of target tiles bought at HR once spend reaches s (a step function).
T: number of target tiles in the region. B: the episode budget.

AUSC              = (1 / (B * T)) * integral_0^B found(s) ds          in [0, 1]
success           = found(B) / T
cost_per_target   = spent / found          (NaN if found = 0)
upgrade_precision = HR buys on target tiles / all HR buys   (NaN if no HR buys)
"""
import numpy as np

SPEND_GRID = np.linspace(0.0, 1.0, 21)  # spend fractions used for average curves


def ausc(spent_steps, found_steps, budget, n_targets):
    """spent_steps/found_steps: cumulative values after each purchase, in order."""
    if n_targets <= 0 or budget <= 0:
        return float("nan")
    s = np.minimum(np.asarray(spent_steps, float), budget)
    f = np.asarray(found_steps, float)
    if len(s) == 0:
        return 0.0
    nxt = np.r_[s[1:], budget]
    area = float(np.sum(f * np.clip(nxt - s, 0, None)))
    return area / (budget * n_targets)


def curve_on_grid(spent_steps, found_steps, budget, n_targets, grid=SPEND_GRID):
    """found(s)/T sampled at s = grid * budget (right-continuous step function)."""
    s = np.asarray(spent_steps, float)
    f = np.asarray(found_steps, float)
    out = np.zeros(len(grid))
    for i, g in enumerate(grid):
        k = np.searchsorted(s, g * budget + 1e-9, side="right") - 1
        out[i] = f[k] / n_targets if k >= 0 else 0.0
    return out


def episode_metrics(spent_steps, found_steps, budget, n_targets, hr_buys, hr_hits):
    spent = float(spent_steps[-1]) if len(spent_steps) else 0.0
    found = int(found_steps[-1]) if len(found_steps) else 0
    return dict(
        spent=spent, found=found, n_targets=int(n_targets),
        ausc=ausc(spent_steps, found_steps, budget, n_targets),
        success=found / n_targets if n_targets else float("nan"),
        cost_per_target=spent / found if found else float("nan"),
        upgrade_precision=hr_hits / hr_buys if hr_buys else float("nan"),
    )
