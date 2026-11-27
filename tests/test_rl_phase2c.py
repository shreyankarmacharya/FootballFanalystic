"""Phase 2c (D15): recentred evidence + double Q-learning.

1. Null world WITH real xG: real appearances (real xG, real v2-long p_base) but outcomes
   redrawn as y ~ Bernoulli(p_base), so the base model is right by construction.
   * same seasons (2022-23 GW16+, 2023-24), constants fit on half of the players (even
     codes), checked on the other half: |mean centred e| < 0.05;
   * CANARY: the raw D9 evidence must fail there (mean < -0.1). That proves the test can see
     M3, which the old null world (no xG) could not.
   * across seasons (constants from 2022-24, checked on 2024-25) centring must remove more
     than half of the raw bias. It cannot remove all of it: real xG still carries the
     season's xG-vs-p_base gap (2024-25: p_base 0.135 vs 1 - exp(-xG) about 0.105), which a
     constant fit on earlier seasons cannot know. First version of this test asserted
     |mean| < 0.05 here and failed (-0.054 / -0.059 / -0.065 for W = 3 / 5 / 8); see E5.
2. Double Q on the existing synthetic worlds (tests/test_rl.py):
   * null world: alpha = 0 for > 80% of decisions;
   * regime-switching world: alpha = 0.4 is modal in high-surprise states, >= 90% of the
     best fixed alpha's reward.
3. Defaults reproduce E4: Q-learning with raw evidence, W=3, gamma=0.8, seed 0 on the
   validation run's training env gives exactly the Q-table in reports/phase2b_policy_val.json.

Needs data/processed/{features,fpl_player_fixture}.parquet (local; not run in Actions).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import rl  # noqa: E402
from test_rl import fixed_totals, synthetic  # noqa: E402

FEATS = ROOT / "data" / "processed" / "features.parquet"
needs_data = pytest.mark.skipif(not FEATS.exists(), reason="needs data/processed (local only)")


# ----------------------------------------------------------------------------
# 1. Null world with the real xG distribution
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def null_xg():
    from models import v2_long
    f = pd.read_parquet(FEATS)
    pf = pd.read_parquet(ROOT / "data" / "processed" / "fpl_player_fixture.parquet",
                         columns=["season", "fixture", "code", "expected_goals"])
    pf["code"] = pf["code"].astype("int64")
    h1 = f[(f["horizon"] == 1) & (f["season"] <= "2024-25")]
    ap = h1[h1["appeared"]]
    m = v2_long(5.0).fit(ap[ap["split"] == "train"])
    apps = ap[["code", "season", "fixture", "round", "kickoff_time"]].copy()
    apps["pb"] = m.predict(ap)
    rng = np.random.default_rng(0)
    apps["y"] = (rng.random(len(apps)) < apps["pb"].to_numpy()).astype(float)   # the base model is right
    apps = apps.merge(pf.rename(columns={"expected_goals": "xg"}), on=["season", "fixture", "code"], how="left")
    cols = ["code", "season", "round", "deadline", "prior_apps", "start_rate"]
    tr = h1[h1["split"] == "train"][cols]
    ev = h1[h1["season"] == "2024-25"][cols]
    seas = sorted(tr["season"].unique())
    a_tr = apps[apps["season"] <= "2023-24"]
    env_tr = rl.build_env(a_tr, tr, seas, aux_col="start_rate")
    env_ev = rl.build_env(apps, ev, ["2024-25"], aux_col="start_rate")
    env_even = rl.build_env(a_tr, tr[tr["code"] % 2 == 0], seas, aux_col="start_rate")
    env_odd = rl.build_env(a_tr, tr[tr["code"] % 2 == 1], seas, aux_col="start_rate")
    return {"tr": env_tr, "ev": env_ev, "even": env_even, "odd": env_odd}


@needs_data
@pytest.mark.parametrize("W", [3, 5, 8])
def test_null_world_xg_centred_evidence_is_unbiased(null_xg, W):
    """Same seasons, independent players: the structural bias (M3) is removed."""
    bins = rl.fit_bins(null_xg["even"], W)
    c = rl.fit_centre(null_xg["even"], W, bins)
    raw = rl.evidence_stats(null_xg["odd"], W)
    cen = rl.evidence_stats(null_xg["odd"], W, c)
    assert abs(cen["mean"]) < 0.05, (W, cen, c)
    if W == 3:   # canary: the raw D9 evidence is biased low even when the base model is right (M3)
        assert raw["mean"] < -0.1, raw


@needs_data
@pytest.mark.parametrize("W", [3, 5, 8])
def test_null_world_xg_centring_transfers_across_seasons(null_xg, W):
    """Constants from 2022-24, checked on 2024-25: most, not all, of the bias goes."""
    bins = rl.fit_bins(null_xg["tr"], W)
    c = rl.fit_centre(null_xg["tr"], W, bins)
    raw = rl.evidence_stats(null_xg["ev"], W)
    cen = rl.evidence_stats(null_xg["ev"], W, c)
    assert raw["mean"] < -0.1, raw
    assert abs(cen["mean"]) < 0.5 * abs(raw["mean"]), (W, raw, cen)


@needs_data
def test_centre_none_is_raw(null_xg):
    env_tr = null_xg["tr"]
    for W in (3, 5, 8):
        assert np.array_equal(env_tr.e(W), env_tr.e(W, None))


# ----------------------------------------------------------------------------
# 2. Double Q on the synthetic worlds
# ----------------------------------------------------------------------------

def test_double_q_null_world_recovers_alpha0():
    env = synthetic(true_sd=0.0)
    W = 5
    bins = rl.fit_bins(env, W)
    tot = fixed_totals(env, W, bins)
    Q, _ = rl.train_q(env, W, bins, gamma=0.9, seed=0, passes=50, learner="double_q")
    assert Q.shape == (2, rl.N_STATES, len(rl.ALPHAS))
    r = rl.simulate(env, W, bins, "frozen", Q=Q.copy())
    share = np.bincount(r["action"], minlength=len(rl.ALPHAS)) / len(r["action"])
    assert share[0] > 0.8, share
    assert r["reward"].sum() > tot[0.05], (r["reward"].sum(), tot)


def test_double_q_informative_world_recovers_alpha04():
    env = synthetic(true_sd=1.0, every=5, noiseless=True)
    W = 3
    bins = rl.fit_bins(env, W)
    tot = fixed_totals(env, W, bins)
    assert max(tot, key=tot.get) == 0.4, tot
    Q, _ = rl.train_q(env, W, bins, gamma=0.9, seed=0, passes=50, learner="double_q")
    r = rl.simulate(env, W, bins, "frozen", Q=Q.copy())
    hi = ((r["state"] // 9) % 3) != 1
    share = np.bincount(r["action"][hi], minlength=len(rl.ALPHAS)) / hi.sum()
    assert share.argmax() == len(rl.ALPHAS) - 1, share
    assert r["reward"].sum() >= 0.9 * tot[0.4], (r["reward"].sum(), tot)


def test_double_q_frozen_uses_sum_and_ties_to_alpha0():
    env = synthetic(n_players=20, n_gw=6)
    bins = rl.fit_bins(env, 3)
    Q = np.zeros((2, rl.N_STATES, len(rl.ALPHAS)))
    r = rl.simulate(env, 3, bins, "frozen", Q=Q)
    assert (r["action"] == 0).all()                  # unvisited -> alpha 0
    Q[0, :, 3] = 1.0
    Q[1, :, 4] = 0.6
    Q[1, :, 3] = -0.5                                # QA+QB: a3 = 0.5, a4 = 0.6 -> a4
    r = rl.simulate(env, 3, bins, "frozen", Q=Q)
    assert (r["action"] == 4).all()


# ----------------------------------------------------------------------------
# 3. Defaults reproduce E4 exactly
# ----------------------------------------------------------------------------

@needs_data
def test_defaults_reproduce_e4_q_table():
    import run_phase2 as P2
    import run_phase2b as B
    pol = json.loads((ROOT / "reports" / "phase2b_policy_val.json").read_text())
    assert (pol["W"], pol["gamma"]) == (3, 0.8)
    f, pf = P2.load()
    P = B.prepare(f, pf, ("train",), "2024-25", 5.0)
    bins = rl.fit_bins(P["env_tr"], 3)
    Q, _ = rl.train_q(P["env_tr"], 3, bins, 0.8, 0, B.PASSES, B.EPS_START, B.EPS_END, B.LR)
    assert Q.shape == (rl.N_STATES, len(rl.ALPHAS))
    assert np.array_equal(np.round(Q, 8), np.array(pol["seeds"]["0"]["Q"]))
