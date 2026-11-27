"""Tests for the Phase 2 RL environment and Q-learning (scripts/rl.py).

1. Synthetic recovery: Q-learning must find the known best step size.
   * "null" world: every player's true offset is 0, so any move away from the base
     model only adds noise -> the best alpha is 0.
   * "informative" world: large true offsets that switch every 5 GWs and a noiseless
     signal -> the best alpha is the largest (0.4), chosen in high-surprise states.
2. Environment leakage (real data, 2023-24 as a sample season):
   * every state window appearance kicked off before the decision deadline,
     every reward fixture kicked off at/after it (checked inside build_env, and
     re-checked here);
   * perturbing outcomes at/after a cutoff D leaves every state, action and b
     decided before D unchanged (for a fixed-alpha policy and a frozen Q policy).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import rl  # noqa: E402


def synthetic(n_players=300, n_gw=30, true_sd=0.0, every=5, noiseless=False, seed=0):
    """Players appear every GW with base p 0.12; outcomes from sigmoid(logit p + b_true).
    b_true ~ N(0, true_sd^2) is redrawn every `every` GWs (regime switches). In the
    noiseless world the signal equals the true probability (y = p_true, 1-exp(-xG) = p_true)."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2030-08-01", tz="UTC")
    apps, slots = [], []
    for c in range(n_players):
        b_true = 0.0
        for g in range(n_gw):
            if true_sd and g % every == 0:
                b_true = rng.normal(0, true_sd)
            p_true = rl.sigmoid(rl.logit(0.12) + b_true)
            dl = t0 + pd.Timedelta(days=7 * g)
            y = p_true if noiseless else float(rng.random() < p_true)
            xg = -np.log(1 - p_true) if noiseless else np.nan
            apps.append({"code": c, "season": "2030-31", "fixture": g, "round": g + 1,
                         "kickoff_time": dl + pd.Timedelta(hours=3), "y": y, "xg": xg, "pb": 0.12})
            slots.append({"code": c, "season": "2030-31", "round": g + 1, "deadline": dl,
                          "prior_apps": g, "mins_trend": 0.0})
    return rl.build_env(pd.DataFrame(apps), pd.DataFrame(slots), ["2030-31"])


def fixed_totals(env, W, bins):
    return {float(a): rl.simulate(env, W, bins, "fixed", alpha_fixed=a)["reward"].sum() for a in rl.ALPHAS}


def test_synthetic_null_world_recovers_alpha0():
    """True offsets are 0: every move away from the base model only adds noise."""
    env = synthetic(true_sd=0.0)
    W = 5
    bins = rl.fit_bins(env, W)
    tot = fixed_totals(env, W, bins)
    assert max(tot, key=tot.get) == 0.0, tot
    Q, _ = rl.train_q(env, W, bins, gamma=0.9, seed=0, passes=50)
    r = rl.simulate(env, W, bins, "frozen", Q=Q.copy())
    share = np.bincount(r["action"], minlength=len(rl.ALPHAS)) / len(r["action"])
    assert share[0] > 0.8, share
    assert r["reward"].sum() > tot[0.05], (r["reward"].sum(), tot)   # beats even the smallest fixed step


def test_synthetic_informative_world_recovers_alpha04():
    """Large offsets that switch every 5 GWs, noiseless signal: the best step is the largest (0.4),
    and it matters most right after a switch (high |surprise|)."""
    env = synthetic(true_sd=1.0, every=5, noiseless=True)
    W = 3
    bins = rl.fit_bins(env, W)
    tot = fixed_totals(env, W, bins)
    assert max(tot, key=tot.get) == 0.4, tot
    Q, _ = rl.train_q(env, W, bins, gamma=0.9, seed=0, passes=50)
    r = rl.simulate(env, W, bins, "frozen", Q=Q.copy())
    surprise_bucket = (r["state"] // 9) % 3
    hi = surprise_bucket != 1
    share = np.bincount(r["action"][hi], minlength=len(rl.ALPHAS)) / hi.sum()
    assert share.argmax() == len(rl.ALPHAS) - 1 and share[-1] > 0.5, share
    assert r["reward"].sum() >= 0.9 * tot[0.4], (r["reward"].sum(), tot)


def test_signal_uses_goals_where_xg_missing():
    s = rl.signal([1, 0, 1], [np.nan, 0.5, 0.0])
    assert s[0] == 1.0 and np.isclose(s[1], 0.5 * (1 - np.exp(-0.5))) and s[2] == 0.5


# ----------------------------------------------------------------------------
# Leakage on real data
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    f = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    pf = pd.read_parquet(ROOT / "data" / "processed" / "fpl_player_fixture.parquet",
                         columns=["season", "fixture", "code", "expected_goals"])
    pf["code"] = pf["code"].astype("int64")
    h1 = f[(f["horizon"] == 1) & (f["season"] <= "2023-24")]
    apps = h1[h1["appeared"]][["code", "season", "fixture", "round", "kickoff_time", "y"]].copy()
    apps["pb"] = 0.12 + 0.05 * np.tanh(h1.loc[apps.index, "xg90"].to_numpy())  # any pre-deadline function works
    apps = apps.merge(pf.rename(columns={"expected_goals": "xg"}), on=["season", "fixture", "code"], how="left")
    slots = h1[h1["season"] == "2023-24"][["code", "season", "round", "deadline", "prior_apps", "mins_trend"]]
    return apps, slots


def test_env_timing_real(real):
    apps, slots = real
    env = rl.build_env(apps, slots, ["2023-24"])
    rl.check_env_timing(env)  # also run inside build_env
    ok = env.d_win >= 0
    assert ok.any() and (env.d_seg >= 0).any()


def test_env_future_perturbation(real):
    apps, slots = real
    env = rl.build_env(apps, slots, ["2023-24"])
    W = 5
    bins = rl.fit_bins(env, W)
    Q = np.random.default_rng(0).normal(size=(rl.N_STATES, len(rl.ALPHAS)))
    cut = pd.Timestamp("2024-01-15", tz="UTC")
    rng = np.random.default_rng(1)
    apps2 = apps.copy()
    m = apps2["kickoff_time"] >= cut
    apps2.loc[m, "y"] = rng.integers(0, 2, int(m.sum()))
    apps2.loc[m, "xg"] = rng.random(int(m.sum())) * 2
    env2 = rl.build_env(apps2, slots, ["2023-24"])
    before = env.d_dl < cut.value
    assert before.any() and (~before).any()
    for mode, kw in (("fixed", {"alpha_fixed": 0.2}), ("frozen", {"Q": Q})):
        r1 = rl.simulate(env, W, bins, mode, **{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
        r2 = rl.simulate(env2, W, bins, mode, **{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
        for key in ("state", "action", "b"):
            assert np.array_equal(r1[key][before], r2[key][before]), (mode, key)
        assert not np.array_equal(r1["b"][~before], r2["b"][~before]), "perturbation had no effect at all"
