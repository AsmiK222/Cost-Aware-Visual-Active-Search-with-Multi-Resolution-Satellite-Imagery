import numpy as np
import pytest

from src.belief.naive import NaiveBelief
from src.env.search_env import SearchEnv, d4_permutation
from src.env.wrappers import GridObsWrapper
from src.eval.metrics import ausc, curve_on_grid, episode_metrics
from src.eval.runner import run_episode
from src.policies.random_policy import RandomPolicy
from src.policies.reference import LRGreedyPolicy, OraclePolicy


def rollout(env, policy_seed=0, **reset_kw):
    obs, info = env.reset(**reset_kw)
    pol, traj = RandomPolicy(policy_seed), []
    term = False
    while not term:
        a = pol.act(obs, None)
        obs, r, term, _, info = env.step(a)
        traj.append((a, r, info["spent"], float(np.nan_to_num(obs["best_score"]).sum())))
    return traj, info


# ------------------------------------------------------------------ shapes and splits
@pytest.mark.parametrize("split", ["train", "val", "test", "test_crossdata"])
def test_obs_shapes_and_dtypes(cfg_path, split):
    env = SearchEnv(cfg_path, split=split)
    for rid in env.region_ids:
        obs, info = env.reset(region_id=rid, budget_fraction=0.2, seed=1)
        h, w = env.regions[rid]["grid"]
        n = h * w
        assert obs["grid_shape"].tolist() == [h, w] and obs["grid_shape"].dtype == np.int32
        assert obs["lr_score"].shape == (n,) and obs["lr_score"].dtype == np.float32
        assert obs["best_score"].shape == (n,) and np.isnan(obs["best_score"]).all()
        assert obs["queried"].shape == (n,) and obs["queried"].dtype == np.int8
        assert obs["action_mask"].shape == (n, 2) and obs["action_mask"].dtype == bool
        assert isinstance(obs["budget_left"], float) and set(obs["costs"]) == {"MR", "HR"}
        assert {"spent", "n_found", "found_mask", "step"} <= set(info)
        assert np.all((obs["lr_score"] >= 0) & (obs["lr_score"] <= 1))


def test_fold_rotation_and_variants(cfg_path):
    tr = SearchEnv(cfg_path, split="train", test_fold=0)
    te = SearchEnv(cfg_path, split="test", test_fold=0)
    va = SearchEnv(cfg_path, split="val", test_fold=0)
    assert "r0_v1" in tr.region_ids or "r0" in te.region_ids  # r0 is fold 0 -> test
    assert "r0" in te.region_ids and "r0_v1" not in te.region_ids  # variants never in eval
    assert not set(tr.region_ids) & set(te.region_ids) and not set(va.region_ids) & set(te.region_ids)
    te2 = SearchEnv(cfg_path, split="test", test_fold=2)
    assert set(te2.region_ids) != set(te.region_ids)
    assert SearchEnv(cfg_path, split="test_crossdata").region_ids == ["d0"]


# ------------------------------------------------------------------ determinism and seeds
def test_determinism(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    a, _ = rollout(env, 3, region_id="r2", budget_fraction=0.3, seed=7)
    b, _ = rollout(env, 3, region_id="r2", budget_fraction=0.3, seed=7)
    assert a == b
    o1, _ = env.reset(region_id="r2", seed=7)
    o2, _ = env.reset(region_id="r2", seed=8)
    assert not np.allclose(o1["lr_score"], o2["lr_score"])  # stub noise depends on the seed


def test_random_region_sampling_is_seeded(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    r1 = [env.reset(seed=s)[1]["region_id"] for s in range(10)]
    r2 = [env.reset(seed=s)[1]["region_id"] for s in range(10)]
    assert r1 == r2 and len(set(r1)) > 1


# ------------------------------------------------------------------ masking and budget
def test_mask_rules(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    obs, info = env.reset(region_id="r2", budget_fraction=0.3, seed=0)
    obs, *_ = env.step((5, "MR"))
    assert not obs["action_mask"][5, 0] and obs["action_mask"][5, 1]  # MR once, HR still allowed
    with pytest.raises(ValueError):
        env.step((5, "MR"))
    obs, *_ = env.step((5, "HR"))
    assert not obs["action_mask"][5].any()
    with pytest.raises(ValueError):
        env.step((5, "HR"))
    with pytest.raises(ValueError):
        env.step((10_000, "HR"))


def test_budget_accounting_and_flat_actions(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    obs, info = env.reset(region_id="r2", budget_fraction=0.1, seed=0)
    B = info["budget"]
    assert B == pytest.approx(0.1 * 144 * 4.0)
    obs, r, term, _, info = env.step(env.encode_action(3, "HR"))
    assert info["spent"] == 4.0 and obs["budget_left"] == pytest.approx(B - 4.0)
    obs, r, term, _, info = env.step((4, 0))  # tier as 0/1
    assert info["spent"] == 5.0 and info["last"]["tier"] == "MR"


def test_unaffordable_masked(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    obs, info = env.reset(region_id="r3", budget_fraction=0.05, seed=0)  # 20 tiles -> budget 4.0
    assert info["budget"] == pytest.approx(4.0)
    obs, *_ , info = env.step((0, "MR"))  # 3.0 left: HR now unaffordable
    assert not obs["action_mask"][:, 1].any() and obs["action_mask"][:, 0].any()


# ------------------------------------------------------------------ reward and termination
def test_found_only_at_hr(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    env.reset(region_id="r2", budget_fraction=0.3, seed=0)
    t = int(np.flatnonzero(env.privileged())[0])
    _, r, *_ , info = env.step((t, "MR"))
    assert r == 0 and info["n_found"] == 0
    _, r, *_ , info = env.step((t, "HR"))
    assert r == 1 and info["n_found"] == 1 and info["found_mask"][t] and info["last"]["hit"]
    neg = int(np.flatnonzero(env.privileged() == 0)[0])
    _, r, *_ = env.step((neg, "HR"))
    assert r == 0


def test_termination_when_nothing_affordable(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    traj, info = rollout(env, 0, region_id="r4", budget_fraction=0.3, seed=0)
    assert info["spent"] <= info["budget"] + 1e-9
    assert info["budget"] - info["spent"] < 1.0  # not even an MR left


def test_termination_when_all_hr(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    obs, info = env.reset(region_id="r3", budget_fraction=1.0, seed=0)  # exactly enough for all HR
    term = False
    for t in range(20):
        assert not term
        obs, r, term, _, info = env.step((t, "HR"))
    assert term and info["n_found"] == info["n_targets"]


def test_privileged_matches_labels(cfg_path, data_dir):
    import pandas as pd
    T = pd.read_parquet(data_dir / "tiles.parquet")
    env = SearchEnv(cfg_path, split="train")
    for rid in env.region_ids:
        env.reset(region_id=rid, seed=0)
        y = T[T.region_id == rid].sort_values("tile_id")["y_present"].to_numpy()
        assert np.array_equal(env.privileged(), y)


# ------------------------------------------------------------------ branching and augmentation
def test_get_set_state_reproduces_rollout(cfg_path):
    env = SearchEnv(cfg_path, split="train")
    env.reset(region_id="r2", budget_fraction=0.3, seed=4)
    env.step((1, "MR"))
    snap = env.get_state()
    out1 = [env.step(a)[1] for a in [(2, "HR"), (9, "HR"), (11, "MR")]]
    s1 = env.get_state()["spent"]
    env.set_state(snap)
    out2 = [env.step(a)[1] for a in [(2, "HR"), (9, "HR"), (11, "MR")]]
    assert out1 == out2 and env.get_state()["spent"] == s1


@pytest.mark.parametrize("k", range(8))
def test_d4_is_a_permutation(k):
    perm, h, w = d4_permutation(5, 9, k)
    assert sorted(perm.tolist()) == list(range(45)) and h * w == 45


def test_augmentation_keeps_labels_and_scores_aligned(cfg_path):
    plain = SearchEnv(cfg_path, split="train")
    aug = SearchEnv(cfg_path, split="train", augment=True)
    shapes = set()
    for seed in range(8):
        o_p, _ = plain.reset(region_id="r8", seed=seed)
        o_a, _ = aug.reset(region_id="r8", seed=seed)
        perm = aug.tile_map
        assert np.array_equal(aug.privileged(), plain.privileged()[perm])
        assert np.allclose(o_a["lr_score"], o_p["lr_score"][perm])
        assert o_a["grid_shape"].prod() == 132
        shapes.add(tuple(o_a["grid_shape"]))
    assert shapes == {(11, 12), (12, 11)}  # rotations swap height and width


# ------------------------------------------------------------------ metrics (known answers)
def test_ausc_known_answers():
    # B = 8, T = 2: HR hit at spend 4 (found 1) and at spend 8 (found 2) -> area 1 * 4 = 4 -> 4 / 16
    assert ausc([4, 8], [1, 2], 8, 2) == pytest.approx(0.25)
    assert ausc([4], [1], 8, 1) == pytest.approx(0.5)          # found 1 of 1 at half the budget
    assert ausc([1, 2], [0, 0], 8, 3) == 0.0
    assert ausc([], [], 8, 3) == 0.0
    assert ausc([0.0], [1], 4, 1) == pytest.approx(1.0)         # found instantly (upper limit)


def test_episode_metrics_and_curve():
    m = episode_metrics([1, 5, 9], [0, 1, 1], budget=12, n_targets=2, hr_buys=2, hr_hits=1)
    assert m["found"] == 1 and m["spent"] == 9 and m["success"] == 0.5
    assert m["cost_per_target"] == 9 and m["upgrade_precision"] == 0.5
    m0 = episode_metrics([4], [0], 8, 2, 1, 0)
    assert np.isnan(m0["cost_per_target"]) and m0["upgrade_precision"] == 0
    c = curve_on_grid([4, 8], [1, 2], 8, 2, grid=np.array([0.0, 0.49, 0.5, 1.0]))
    assert c.tolist() == [0.0, 0.0, 0.5, 1.0]


def test_policies_order_random_greedy_oracle(cfg_path):
    env = SearchEnv(cfg_path, split="train", variants=False)
    res = {}
    for name, mk in {"random": lambda s: RandomPolicy(s), "lr_greedy": lambda s: LRGreedyPolicy(),
                     "oracle": lambda s: OraclePolicy(env)}.items():
        vals = [run_episode(env, mk(s), NaiveBelief(), rid, 0.2, s)[0]["ausc"]
                for rid in env.region_ids for s in range(5)]
        res[name] = np.mean(vals)
    assert res["random"] < res["lr_greedy"] < res["oracle"] <= 1.0


def test_runner_logs_episode(cfg_path, data_dir):
    import json
    env = SearchEnv(cfg_path, split="train", variants=False)
    run_episode(env, RandomPolicy(0), NaiveBelief(), "r2", 0.1, 0, logger_root=str(data_dir / "episodes"),
                policy_name="random")
    rec = json.loads((data_dir / "episodes" / "random" / "r2_0.1_0.json").read_text())
    assert {"policy", "region_id", "budget_fraction", "seed", "strength", "steps"} <= set(rec)
    s = rec["steps"][0]
    assert {"t", "tile", "tier", "cost", "spent", "hit", "score", "p_map", "unc_map", "voi"} <= set(s)
    assert len(s["p_map"]) == 144


# ------------------------------------------------------------------ PPO wrapper
def test_grid_wrapper(cfg_path):
    env = GridObsWrapper(SearchEnv(cfg_path, split="train", augment=True), base_seed=3)
    for _ in range(3):
        obs, info = env.reset()
        assert obs.shape == (8, 12, 12) and obs.dtype == np.float32
        m = env.action_masks()
        assert m.shape == (288,) and m.sum() == 2 * info["n_targets"] * 0 + m.sum()
        h, w = env.unwrapped._s["grid"]
        assert obs[6].sum() == h * w  # valid-tile channel
        rng = np.random.default_rng(0)
        term = False
        while not term:
            a = rng.choice(np.flatnonzero(env.action_masks()))
            obs, r, term, _, info = env.step(a)
        assert info["spent"] <= info["budget"] + 1e-9
    with pytest.raises(ValueError):
        env.reset()
        bad = np.flatnonzero(~env.action_masks())[0]
        env.step(bad)


def test_several_splits_pooled(cfg_path):
    a = SearchEnv(cfg_path, split="test")
    b = SearchEnv(cfg_path, split="test_crossdata")
    both = SearchEnv(cfg_path, split=["test", "test_crossdata"])
    assert set(both.region_ids) == set(a.region_ids) | set(b.region_ids)
    assert both.split == "test+test_crossdata"
