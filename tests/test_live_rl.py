"""Live RL path (D14) = the backtested agent, and it cannot see the future.

1. Replay equivalence: run the live code (`live_forecast.rl_offsets`) as if issuing before
   2026-27 GW11, with every player/team row kicking off at/after that deadline DELETED.
   Its p_base and b for the GW11 h=1 rows must equal the frozen predictions of the
   untouched 2026-27 check (`run_phase2b.py check-2627`, RL frozen seed 0 on v2-long).
2. Guard: the live code refuses if its evidence pool contains an appearance at/after
   the deadline (i.e. if it were handed future rows).
3. Role-state leakage: perturbing outcomes at/after a cutoff leaves every state, action
   and b decided before the cutoff unchanged, with the Phase 2b state (aux = start_rate).

Phase 2c (D15): test 1 also runs for the Phase 2c card (centred evidence and/or double Q), against
the Phase 2c check's predictions (`run_phase2c.py check-2627`), once that card exists.

Needs data/processed/{features,preds_p2b_2627_gw1-11}.parquet (local; not run in Actions).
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
import features as F  # noqa: E402
import live_forecast as L  # noqa: E402
import rl  # noqa: E402

PREDS = ROOT / "data" / "processed" / "preds_p2b_2627_gw1-11.parquet"
P2B_VERSION = "p2b.rl_frozen.v2_long.feat-v2.fit2526"
GW = 11


def p2c_case():
    """(card version, predictions file, model column of the live config in that file) for Phase 2c."""
    cfg_path = ROOT / "reports" / "phase2c_config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text())
    if "selected" not in cfg:
        return None
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_phase2c as C
    s = cfg["selected"]
    return (C.live_version(cfg), ROOT / "data" / "processed" / "preds_p2c_2627_gw1-11.parquet",
            C.rname(s["arm"], s["W"], s["gamma"], s["mode"], s["seed"]))


CASES = {"p2b": (P2B_VERSION, PREDS, "v2_long_rl_frozen_s0"), "p2c": p2c_case()}


def load_case(name):
    case = CASES[name]
    if case is None:
        pytest.skip(f"{name}: no selected config yet")
    version, preds, col = case
    if not (preds.exists() and L.rl_card_path(version).exists()):
        pytest.skip(f"{name}: needs the 2026-27 check predictions and the live RL card {version}")
    card = json.loads(L.rl_card_path(version).read_text())
    if card["rl"]["mode"] != "frozen" and name == "p2b":
        pytest.skip("test compares against frozen seed 0")
    feats = pd.read_parquet(F.FEATURES_PATH)
    pf, tf = F.load_inputs()
    rows = feats[(feats["season"] == "2026-27") & (feats["round"] == GW)]
    D = rows.loc[rows["horizon"] == 1, "deadline"].iloc[0]
    live = rows[rows["deadline"] == D].copy()
    return card, pf, tf, live, D, version, preds, col


@pytest.mark.parametrize("name", ["p2b", "p2c"])
def test_live_replay_matches_backtest_cards(name):
    card, pf, tf, live, D, version, preds, col = load_case(name)
    pf_t, tf_t = pf[pf["kickoff_time"] < D].copy(), tf[tf["kickoff_time"] < D].copy()
    _, base = L.load_rl_card(pf_t, tf_t, print, version=version)
    live["p_base"] = base[1].predict(live)
    b, info = L.rl_offsets(card, base, live, pf_t, tf_t, print)
    assert info["rl_decisions_now"] > 100
    assert info["rl_evidence"] == card["rl"].get("evidence", "raw")
    w = pd.read_parquet(preds).pivot_table(index=["code", "season", "fixture", "horizon"], columns="model", values="p").reset_index()
    live["b_live"] = b
    m = live.merge(w, on=["code", "season", "fixture", "horizon"], how="inner")
    assert len(m) > 100
    b_bt = rl.logit(m[col].to_numpy()) - rl.logit(m["v2_long_b0"].to_numpy())
    assert np.allclose(m["p_base"], m["v2_long_b0"], atol=1e-9)
    assert np.allclose(m["b_live"], b_bt, atol=1e-7)


@pytest.fixture(scope="module")
def setup():
    if not (PREDS.exists() and L.rl_card_path(P2B_VERSION).exists()):
        pytest.skip("needs the 2026-27 check predictions and the live RL card")
    card = json.loads(L.rl_card_path(P2B_VERSION).read_text())
    if card["rl"]["mode"] != "frozen" or card["rl"]["seed"] != 0:
        pytest.skip("test compares against frozen seed 0")
    feats = pd.read_parquet(F.FEATURES_PATH)
    pf, tf = F.load_inputs()
    rows = feats[(feats["season"] == "2026-27") & (feats["round"] == GW)]
    D = rows.loc[rows["horizon"] == 1, "deadline"].iloc[0]
    live = rows[rows["deadline"] == D].copy()          # rows issued at the GW11 deadline (h=1)
    return card, pf, tf, live, D


def test_live_replay_matches_backtest(setup):
    card, pf, tf, live, D = setup
    pf_t, tf_t = pf[pf["kickoff_time"] < D].copy(), tf[tf["kickoff_time"] < D].copy()
    _, base = L.load_rl_card(pf_t, tf_t, print, version=P2B_VERSION)
    live = live.copy()
    live["p_base"] = base[1].predict(live)
    b, info = L.rl_offsets(card, base, live, pf_t, tf_t, print)
    assert info["rl_decisions_now"] > 100
    pr = pd.read_parquet(PREDS)
    w = pr.pivot_table(index=["code", "season", "fixture", "horizon"], columns="model", values="p").reset_index()
    live["b_live"] = b
    m = live.merge(w, on=["code", "season", "fixture", "horizon"], how="inner")
    assert len(m) > 100
    b_bt = rl.logit(m["v2_long_rl_frozen_s0"].to_numpy()) - rl.logit(m["v2_long_b0"].to_numpy())
    assert np.allclose(m["p_base"], m["v2_long_b0"], atol=1e-9)
    assert np.allclose(m["b_live"], b_bt, atol=1e-7)
    assert (np.abs(b_bt) > 1e-6).mean() > 0.3      # non-trivial: most players have moved


def test_live_refuses_future_rows(setup):
    card, pf, tf, live, D = setup
    _, base = L.load_rl_card(pf, tf, print, version=P2B_VERSION)
    live = live.copy()
    live["p_base"] = base[1].predict(live)
    with pytest.raises(L.Refuse):
        L.rl_offsets(card, base, live, pf, tf, print)   # pf still holds GW11 outcomes


def test_role_state_future_perturbation():
    f = pd.read_parquet(F.FEATURES_PATH)
    pf = pd.read_parquet(F.PROC / "fpl_player_fixture.parquet", columns=["season", "fixture", "code", "expected_goals"])
    pf["code"] = pf["code"].astype("int64")
    h1 = f[(f["horizon"] == 1) & (f["season"] <= "2024-25")]
    apps = h1[h1["appeared"]][["code", "season", "fixture", "round", "kickoff_time", "y"]].copy()
    apps["pb"] = 0.12 + 0.05 * np.tanh(h1.loc[apps.index, "log_xg_match_long"].to_numpy() + 2)
    apps = apps.merge(pf.rename(columns={"expected_goals": "xg"}), on=["season", "fixture", "code"], how="left")
    slots = h1[h1["season"] == "2024-25"][["code", "season", "round", "deadline", "prior_apps", "start_rate"]]
    env = rl.build_env(apps, slots, ["2024-25"], aux_col="start_rate")
    W = 3
    bins = rl.fit_bins(env, W)
    assert bins.aux_name == "role_start_rate"
    Q = np.random.default_rng(0).normal(size=(rl.N_STATES, len(rl.ALPHAS)))
    cut = pd.Timestamp("2025-01-10", tz="UTC")
    rng = np.random.default_rng(2)
    apps2 = apps.copy()
    m = apps2["kickoff_time"] >= cut
    apps2.loc[m, "y"] = rng.integers(0, 2, int(m.sum()))
    apps2.loc[m, "xg"] = rng.random(int(m.sum())) * 2
    env2 = rl.build_env(apps2, slots, ["2024-25"], aux_col="start_rate")
    before = env.d_dl < cut.value
    assert before.any() and (~before).any()
    r1 = rl.simulate(env, W, bins, "frozen", Q=Q.copy())
    r2 = rl.simulate(env2, W, bins, "frozen", Q=Q.copy())
    for key in ("state", "action", "b"):
        assert np.array_equal(r1[key][before], r2[key][before]), key
    assert not np.array_equal(r1["b"][~before], r2["b"][~before])
    # role bucket comes from the (pre-deadline) start-rate feature
    role = (r1["state"] // 3) % 3
    assert set(np.unique(role)) == {0, 1, 2}
