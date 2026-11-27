#!/usr/bin/env python3
"""Phase 2c: recentred evidence + double Q-learning on the v2-long base (E5, D15).

    .venv/bin/python scripts/run_phase2c.py register
        write the design, selection rule and live-switch criteria to reports/phase2c_config.json
        BEFORE any Phase 2c result exists (refuses to overwrite)
    .venv/bin/python scripts/run_phase2c.py val
        fit on train (2022-23 GW16+, 2023-24) -> evaluate 2024-25: all arms x W x gamma x 5 seeds;
        checks that the E4 arm reproduces E4 exactly; selects the Phase 2c config and evaluates
        the pre-registered live-switch criteria
    .venv/bin/python scripts/run_phase2c.py check-2627 --through-gw 11
        fit on 2022-23 GW16+ .. 2025-26 -> score 2026-27 GWs never scored by Phase 2c (own ledger
        reports/phase2c_2627_ledger.json). GW1-11 are labelled "2026-27 GW1-11, seen once"
        (Phase 2b scored them once); GW12+ "untouched"
    .venv/bin/python scripts/run_phase2c.py live-card
        freeze the selected Phase 2c config as a live card in forecasts/models/

There is deliberately NO final-test command: 2025-26 is not scored again (D12, D15).

Plain-language summary
----------------------
E4 found two problems with the RL agent on v2-long:
* M3: the evidence e is biased low (mean -0.30 at W = 3 on validation), so the offset b
  drifts down and forecasts are about 1 point too low. Fix: "centred" evidence,
  e_c = clip(clip(e_raw) - c[role]), with c[role] fit in the TRAINING environment so that
  the centred evidence has mean 0 there.
* Maximisation bias: Q-learning acts on max over very noisy Q-values, so "move" looks better
  than "don't move" by luck. Fix: double Q-learning (two tables; one picks the action, the
  other values it).
Arms (all on v2_long k = 5): e4 = raw + Q (must reproduce E4), A = raw + double Q,
B = centred + Q, C = centred + double Q; plus fixed alpha on centred evidence and the
supervised references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl  # noqa: E402
import run_phase2b as B  # noqa: E402
from evaluate import KEY, evaluate  # noqa: E402

P2 = B.P2
ROOT, REPORTS, PROC, MODELS_DIR = B.ROOT, B.REPORTS, B.PROC, B.MODELS_DIR
CONFIG = REPORTS / "phase2c_config.json"
LEDGER_2627 = REPORTS / "phase2c_2627_ledger.json"
FEATURES_VERSION = B.FEATURES_VERSION

ARMS = {"e4": ("raw", "q"), "A": ("raw", "double_q"), "B": ("centred", "q"), "C": ("centred", "double_q")}
NEW_ARMS = ("A", "B", "C")
CENTRE_METHOD = "fixed_point"
W_GRID, GAMMA_GRID, FIXED_ALPHAS, SEEDS = B.W_GRID, B.GAMMA_GRID, B.FIXED_ALPHAS, B.SEEDS
PASSES, LR, EPS_START, EPS_END, EPS_ONLINE = B.PASSES, B.LR, B.EPS_START, B.EPS_END, B.EPS_ONLINE
LIVE_SEED = 0
E4_LIVE = {"arm": "e4", "W": 3, "gamma": 0.8, "mode": "frozen", "seed": 0}
E4_LIVE_VAL_LL = 0.33787          # 5-seed mean, reports/phase2b_val.md (rounded to 5 decimals)
SEEN_ONCE_THROUGH = 11            # 2026-27 GW1-11 were scored once by Phase 2b (reports/phase2b_2627_ledger.json)
SLICES_E = B.SLICES_E
ROLE_SLICES = B.ROLE_SLICES
ROLE_NAMES = ("mostly sub", "mixed", "mostly starts")


def mv(name: str) -> str:
    return f"p2c.{name}.{FEATURES_VERSION}"


def stamp() -> str:
    return B.stamp()


def rname(arm, W, g, mode, s) -> str:
    return f"{arm}_w{W}_g{g:g}_{mode}_s{s}"


# ----------------------------------------------------------------------------
# Pre-registration
# ----------------------------------------------------------------------------

def design_block() -> dict:
    return {
        "arms": {k: {"evidence": e, "learner": l} for k, (e, l) in ARMS.items()},
        "base": "v2_long, k_long from reports/phase2b_config.json (5)",
        "grid": {"W": list(W_GRID), "gamma": list(GAMMA_GRID), "seeds": list(SEEDS)},
        "fixed_alpha_centred": {"alpha": list(FIXED_ALPHAS), "W": list(W_GRID)},
        "unchanged_from_D13": "state (count x surprise x role x b), alpha set, Brier-improvement reward, 50 passes, "
                              "eps 0.3->0.05, per-deadline batch step 0.05, online eps 0.05, timing guards",
        "centred_evidence": {
            "formula": "e_c = clip(clip(e_raw, +-1.5) - c[W, role], +-1.5); decisions without any prior appearance keep e = 0",
            "c": "per W and role tertile (training-env tertiles of start rate), from the TRAINING env only "
                 "(out-of-fold p_base; e_raw does not depend on b)",
            "method": CENTRE_METHOD,
            "method_why": "the brief's c = mean(clip(e_raw)) leaves the training mean of e_c at -0.031 (W=3), "
                          "-0.017 (W=5), -0.010 (W=8) because the re-clip trims the positive tail again; the "
                          "fixed point solves mean(e_c) = 0 per role in the training env (target |mean| < 0.02). "
                          "Decided from training-env numbers only, before any Phase 2c validation result.",
            "surprise": "not centred (bucketed at training quantiles; a constant shift is absorbed)"},
        "double_q": "two tables QA, QB; per sample a seeded coin flip picks the table it updates (within each "
                    "deadline batch, each table takes one 0.05 step per visited cell toward the mean of ITS "
                    "samples' targets); target for QA = r + gamma * QB[s', argmax QA[s']] and symmetrically; "
                    "terminal targets = r; acting (behaviour, frozen, live) = argmax(QA + QB), ties -> smallest alpha",
    }


def criteria_block() -> dict:
    return {
        "selection": "among the NEW arms A, B, C (e4 is the incumbent live config and the reference for criterion 1): "
                     "the (arm, W, gamma) with the lowest 5-seed mean validation log loss (mean over h=1..3) under the "
                     "FROZEN policy (as E4). Frozen vs online: same rule as E4: online only if its 5-seed mean is lower "
                     "at the chosen (arm, W, gamma). Live seed = 0.",
        "live_switch_only_if_all": {
            "1_beats_live": f"5-seed mean val log loss (chosen mode) < the current live config's (e4 frozen W3 gamma0.8, "
                            f"{E4_LIVE_VAL_LL}; the exact reproduced value is used)",
            "2_mean_b": "5-seed mean of b over the scored validation rows (h=1..3, chosen mode) within +-0.03",
            "3_mean_p_h1": "5-seed mean of p at h=1 within 0.2 points (0.002) of v2_long b=0's mean p at h=1",
        },
        "thresholds": {"mean_b_abs_max": 0.03, "mean_p_h1_abs_diff_max": 0.002},
        "labels": {"val": "validation 2024-25 is also the tuning set; picking the best of 3 arms x 9 configs is "
                          "optimistic, so its numbers are optimistic",
                   "2627_seen_once": "2026-27 GW1-11, seen once (scored once before by Phase 2b's check)",
                   "2627_untouched": "2026-27 GW12+, untouched",
                   "2025-26": "not used for any Phase 2c score (D12: used up)"},
        "if_not_met": "the live model stays p2b.rl_frozen.v2_long.feat-v2.fit2526 and E5 says so",
    }


def cmd_register(a) -> None:
    if CONFIG.exists():
        sys.exit(f"{CONFIG.name} already exists (registered {json.loads(CONFIG.read_text())['registered_at']}); "
                 "pre-registration is written once")
    cfg2b = json.loads(B.CONFIG.read_text())
    reg = {"registered_at": stamp(), "decision": "D15", "k_long": cfg2b["k_long"],
           "design": design_block(), "criteria": criteria_block()}
    reg["registered_sha256"] = hashlib.sha256(json.dumps({k: reg[k] for k in ("k_long", "design", "criteria")},
                                                         sort_keys=True).encode()).hexdigest()
    CONFIG.write_text(json.dumps(reg, indent=1))
    print(f"registered {CONFIG.relative_to(ROOT)} at {reg['registered_at']}")


def read_cfg(need_selected: bool = False) -> dict:
    if not CONFIG.exists():
        sys.exit("run `register` first: the criteria must be written before any result")
    cfg = json.loads(CONFIG.read_text())
    h = hashlib.sha256(json.dumps({k: cfg[k] for k in ("k_long", "design", "criteria")}, sort_keys=True).encode()).hexdigest()
    if h != cfg["registered_sha256"]:
        sys.exit("the pre-registered block of phase2c_config.json was edited after registration")
    if need_selected and "selected" not in cfg:
        sys.exit("run `val` first")
    return cfg


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------

def run_arm(P, arm, W, gamma, seed) -> dict:
    """Train on the training env, then evaluate frozen and online on the evaluation env.
    For arm e4 this is exactly run_phase2b.run_rl (raw evidence, Q-learning)."""
    evidence, learner = ARMS[arm]
    bins = rl.fit_bins(P["env_tr"], W)
    centre = rl.fit_centre(P["env_tr"], W, bins, CENTRE_METHOD) if evidence == "centred" else None
    Q, curve = rl.train_q(P["env_tr"], W, bins, gamma, seed, PASSES, EPS_START, EPS_END, LR,
                          learner=learner, centre=centre)
    fz = rl.simulate(P["env_ev"], W, bins, "frozen", Q=Q.copy(), centre=centre)
    on = rl.simulate(P["env_ev"], W, bins, "online", Q=Q.copy(), eps=EPS_ONLINE, lr=LR, gamma=gamma,
                     rng=np.random.default_rng(1000 + seed), centre=centre)
    return {"Q": Q, "curve": curve, "frozen": fz, "online": on, "bins": bins, "centre": centre}


def b_rows(P, b_dec) -> np.ndarray:
    return rl.b_for_rows(P["env_ev"], b_dec, P["ev_rows"])


def run_stats(P, r) -> dict:
    ev = P["ev_rows"]
    h1 = (ev["horizon"] == 1).to_numpy()
    out = {}
    for mode in ("frozen", "online"):
        b = b_rows(P, r[mode]["b"])
        p = rl.sigmoid(rl.logit(ev["p_v2_long"].to_numpy()) + b)
        out[f"{mode}_ll"] = B.mean_ll(P, p)
        out[f"{mode}_mean_b"] = float(b.mean())
        out[f"{mode}_mean_p_h1"] = float(p[h1].mean())
        out[f"{mode}_alpha0"] = float((r[mode]["action"] == 0).mean())
    return out


def grid(P) -> tuple[pd.DataFrame, dict]:
    rows, runs = [], {}
    for arm in ARMS:
        for W in W_GRID:
            for g in GAMMA_GRID:
                for s in SEEDS:
                    r = run_arm(P, arm, W, g, s)
                    runs[(arm, W, g, s)] = r
                    rows.append({"arm": arm, "W": W, "gamma": g, "seed": s, **run_stats(P, r)})
                print(f"  {arm} W={W} γ={g}: frozen {np.mean([x['frozen_ll'] for x in rows[-5:]]):.5f} "
                      f"online {np.mean([x['online_ll'] for x in rows[-5:]]):.5f}", flush=True)
    return pd.DataFrame(rows), runs


def agg_grid(g: pd.DataFrame, base_ll: float) -> pd.DataFrame:
    a = g.groupby(["arm", "W", "gamma"], sort=False).agg(
        frozen_ll=("frozen_ll", "mean"), frozen_sd=("frozen_ll", "std"),
        online_ll=("online_ll", "mean"), online_sd=("online_ll", "std"),
        frozen_mean_b=("frozen_mean_b", "mean"), online_mean_b=("online_mean_b", "mean"),
        frozen_mean_p_h1=("frozen_mean_p_h1", "mean"), online_mean_p_h1=("online_mean_p_h1", "mean"),
        frac_alpha0=("frozen_alpha0", "mean")).reset_index()
    a["frozen_vs_b0_x1000"] = (a["frozen_ll"] - base_ll) * 1000
    a["online_vs_b0_x1000"] = (a["online_ll"] - base_ll) * 1000
    return a


def fixed_grid(P, base_ll) -> pd.DataFrame:
    rows = []
    for ev_kind in ("raw", "centred"):
        for W in W_GRID:
            bins = rl.fit_bins(P["env_tr"], W)
            c = rl.fit_centre(P["env_tr"], W, bins, CENTRE_METHOD) if ev_kind == "centred" else None
            for a in FIXED_ALPHAS:
                r = rl.simulate(P["env_ev"], W, bins, "fixed", alpha_fixed=a, centre=c)
                b = b_rows(P, r["b"])
                p = rl.sigmoid(rl.logit(P["ev_rows"]["p_v2_long"].to_numpy()) + b)
                ll = B.mean_ll(P, p)
                rows.append({"evidence": ev_kind, "W": W, "alpha": a, "mean_logloss": ll,
                             "vs_b0_x1000": (ll - base_ll) * 1000, "mean_b": float(b.mean())})
    return pd.DataFrame(rows)


def evidence_diag(P) -> pd.DataFrame:
    """Mean evidence and clip shares, training env and evaluation env (b = 0: e does not depend on b)."""
    rows = []
    for W in W_GRID:
        bins = rl.fit_bins(P["env_tr"], W)
        for method in ("mean", CENTRE_METHOD):
            c = rl.fit_centre(P["env_tr"], W, bins, method)
            for env_name in ("env_tr", "env_ev"):
                env = P[env_name]
                for kind, cc in (("raw", None), (f"centred ({method})", c)):
                    if kind == "raw" and method != CENTRE_METHOD:
                        continue
                    st = rl.evidence_stats(env, W, cc)
                    rb = rl.bucket(env.d_trend, bins.trend)
                    e, has = env.e(W, cc), env.has_evidence(W)
                    rows.append({"W": W, "env": "training" if env_name == "env_tr" else "evaluation", "evidence": kind,
                                 "c[sub, mixed, starts]": "" if cc is None else ", ".join(f"{x:+.3f}" for x in cc.c),
                                 "n": st["n"], "mean": st["mean"], "median": st["median"],
                                 "clip −1.5": st["clip_lo"], "clip +1.5": st["clip_hi"],
                                 **{f"mean ({ROLE_NAMES[k]})": float(e[has & (rb == k)].mean()) for k in range(3)}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# E4 reproduction
# ----------------------------------------------------------------------------

def e4_repro(P, agg: pd.DataFrame, runs: dict) -> dict:
    """E4 arm must reproduce E4 exactly: Q-tables (8 dp, as stored), the frozen/online predictions
    saved by Phase 2b, and the tuning grid as printed in reports/phase2b_val.md (5 dp)."""
    out = {}
    pol = json.loads((REPORTS / "phase2b_policy_val.json").read_text())
    W, g = pol["W"], pol["gamma"]
    out["q_tables_equal"] = all(np.array_equal(np.round(runs[("e4", W, g, s)]["Q"], 8), np.array(pol["seeds"][str(s)]["Q"]))
                                for s in SEEDS)
    pr = pd.read_parquet(PROC / "preds_p2b_val.parquet")
    w = pr.pivot_table(index=KEY, columns="model", values="p", aggfunc="first")
    ev = P["ev_rows"]
    ok = True
    for s in SEEDS:
        for mode in ("frozen", "online"):
            p = B.apply_b(P, runs[("e4", W, g, s)][mode]["b"])
            ref = w.loc[pd.MultiIndex.from_frame(ev[KEY]), f"v2_long_rl_{mode}_s{s}"].to_numpy()
            ok &= bool(np.array_equal(p, ref))
    out["preds_equal"] = ok
    md = (REPORTS / "phase2b_val.md").read_text()
    sec = md[md.index("RL on v2_long (mean over 5 seeds)"):]
    tab = {}
    for line in sec.splitlines()[4:13]:
        c = [x.strip() for x in line.strip("|").split("|")]
        tab[(int(c[0]), float(c[1]))] = (float(c[2]), float(c[4]))
    e4 = agg[agg["arm"] == "e4"]
    out["grid_equal_5dp"] = all(
        (round(r.frozen_ll, 5), round(r.online_ll, 5)) == tab[(int(r.W), float(r.gamma))] for r in e4.itertuples())
    out["live_config_val_ll"] = float(e4[(e4["W"] == 3) & (e4["gamma"] == 0.8)]["frozen_ll"].iloc[0])
    out["all_equal"] = out["q_tables_equal"] and out["preds_equal"] and out["grid_equal_5dp"]
    return out


# ----------------------------------------------------------------------------
# Selection + criteria
# ----------------------------------------------------------------------------

def select(agg: pd.DataFrame, repro: dict, cfg: dict) -> dict:
    new = agg[agg["arm"].isin(NEW_ARMS)]
    br = new.loc[new["frozen_ll"].idxmin()]
    mode = "online" if br["online_ll"] < br["frozen_ll"] else "frozen"
    ll, mb, mp = br[f"{mode}_ll"], br[f"{mode}_mean_b"], br[f"{mode}_mean_p_h1"]
    th = cfg["criteria"]["thresholds"]
    best_per_arm = {arm: {"W": int(r["W"]), "gamma": float(r["gamma"])}
                    for arm, r in ((a_, agg[agg["arm"] == a_].loc[agg[agg["arm"] == a_]["frozen_ll"].idxmin()]) for a_ in ARMS)}
    sel = {"arm": br["arm"], "evidence": ARMS[br["arm"]][0], "learner": ARMS[br["arm"]][1],
           "W": int(br["W"]), "gamma": float(br["gamma"]), "mode": mode, "seed": LIVE_SEED,
           "why_mode": f"5-seed mean val log loss at the chosen config: frozen {br['frozen_ll']:.5f}, online {br['online_ll']:.5f}",
           "best_per_arm": best_per_arm}
    crit = {"1_beats_live": {"value": float(ll), "threshold": repro["live_config_val_ll"],
                             "pass": bool(ll < repro["live_config_val_ll"])},
            "2_mean_b": {"value": float(mb), "threshold": th["mean_b_abs_max"], "pass": bool(abs(mb) <= th["mean_b_abs_max"])},
            "3_mean_p_h1": {"value": float(mp), "v2_long_b0": None, "threshold": th["mean_p_h1_abs_diff_max"]}}
    return sel, crit


# ----------------------------------------------------------------------------
# Experiment at the selected configs + evaluation
# ----------------------------------------------------------------------------

def experiment(P, sel: dict, runs: dict | None = None) -> dict:
    ev = P["ev_rows"]
    preds = [ev[KEY].assign(model="a_base_rate", p=ev["p_a_base_rate"].to_numpy()),
             ev[KEY].assign(model="c_pooled_lr_v1", p=ev["p_c_pooled_lr"].to_numpy()),
             ev[KEY].assign(model="v2_short", p=ev["p_v2_short"].to_numpy()),
             ev[KEY].assign(model="v2_long_b0", p=ev["p_v2_long"].to_numpy())]
    fixed = {}
    for kind, (af, Wf) in (("raw", (sel["fixed_raw"]["alpha"], sel["fixed_raw"]["W"])),
                           ("centred", (sel["fixed_centred"]["alpha"], sel["fixed_centred"]["W"]))):
        bins = rl.fit_bins(P["env_tr"], Wf)
        c = rl.fit_centre(P["env_tr"], Wf, bins, CENTRE_METHOD) if kind == "centred" else None
        r = rl.simulate(P["env_ev"], Wf, bins, "fixed", alpha_fixed=af, centre=c)
        name = f"fixed_{kind}_a{af:g}_w{Wf}"
        fixed[kind] = name
        preds.append(ev[KEY].assign(model=name, p=B.apply_b(P, r["b"])))
    configs = {arm: (c["W"], c["gamma"]) for arm, c in sel["best_per_arm"].items()}
    configs["e4"] = (E4_LIVE["W"], E4_LIVE["gamma"])          # the live config (= E4's choice)
    configs[sel["arm"]] = (sel["W"], sel["gamma"])
    out_runs = {}
    for arm, (W, g) in configs.items():
        for s in SEEDS:
            r = runs[(arm, W, g, s)] if runs is not None else run_arm(P, arm, W, g, s)
            out_runs[(arm, W, g, s)] = r
            for mode in ("frozen", "online"):
                preds.append(ev[KEY].assign(model=rname(arm, W, g, mode, s), p=B.apply_b(P, r[mode]["b"])))
    return {"preds": pd.concat(preds, ignore_index=True), "runs": out_runs, "configs": configs, "fixed": fixed}


def refs_for(sel, E) -> dict:
    live = rname("e4", E4_LIVE["W"], E4_LIVE["gamma"], "frozen", 0)
    return {"a_base_rate": "a_base_rate", "v2_short": "v2_short", "v2_long_b0": "v2_long_b0",
            "fixed_centred": E["fixed"]["centred"], "live_e4": live}


def evaluate_all(E, refs, lab, Bn, score_mask=None) -> dict:
    preds = E["preds"]
    if score_mask is not None:
        preds = preds[score_mask(preds)]
    return {k: evaluate(preds, ref=v, lab=lab, B=Bn, slices=B.SLICES_2B) for k, v in refs.items()}


def comparisons_md(res, E, sel) -> list[str]:
    a, W, g, m = sel["arm"], sel["W"], sel["gamma"], sel["mode"]
    chosen = f"{a}_w{W}_g{g:g}_{m}_s"
    rows = [(f"Phase 2c chosen ({a}, W={W}, γ={g:g}, {m}) vs (ii) v2_short", chosen, "v2_short"),
            ("Phase 2c chosen vs (iii) v2_long b=0", chosen, "v2_long_b0"),
            ("Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)", chosen, "live_e4"),
            ("Phase 2c chosen vs best fixed α (centred)", chosen, "fixed_centred")]
    for arm, (Wa, ga) in E["configs"].items():
        for mode in ("frozen", "online"):
            rows.append((f"arm {arm} ({ARMS[arm][0]}, {ARMS[arm][1]}) W={Wa} γ={ga:g} {mode} vs (iii) v2_long b=0",
                         f"{arm}_w{Wa}_g{ga:g}_{mode}_s", "v2_long_b0"))
    rows += [("best fixed α (centred) vs (iii) v2_long b=0", E["fixed"]["centred"], "v2_long_b0"),
             ("best fixed α (raw, E4) vs (iii) v2_long b=0", E["fixed"]["raw"], "v2_long_b0"),
             ("(iii) v2_long b=0 vs (ii) v2_short", "v2_long_b0", "v2_short"),
             ("(ii) v2_short vs (i) base rate", "v2_short", "a_base_rate")]
    md = ["Δ = model − reference ×10⁻³; negative = the model is better. RL rows: mean over 5 seeds, range of the "
          "seed point estimates, and how many seeds' paired 95% CIs lie entirely below / above 0.", "",
          B.headline(res, rows).to_markdown(index=False), "",
          "### Per-seed paired CIs, chosen vs v2_short (all players, Δlog loss ×1000)", "", B.per_seed(res["v2_short"], chosen), "",
          "### Per-seed paired CIs, chosen vs v2_long b=0", "", B.per_seed(res["v2_long_b0"], chosen), "",
          "### Per-seed paired CIs, chosen vs current live (E4 seed 0)", "", B.per_seed(res["live_e4"], chosen), ""]
    return md


def mean_table(res_a: pd.DataFrame, E) -> pd.DataFrame:
    """Mean p vs observed rate, h=1, per model (seed means for RL), all players and by ex-ante role."""
    r = res_a[(res_a["horizon"] == 1) & res_a["slice"].isin(("all",) + ROLE_SLICES)].copy()
    r["group"] = r["model"].str.replace(r"_s\d+$", "", regex=True)
    t = r.groupby(["group", "slice"]).agg(mean_p=("mean_p", "mean"), rate=("rate", "first"), n=("n", "first")).reset_index()
    t["cell"] = [f"{x.mean_p:.4f} vs {x.rate:.4f}" for x in t.itertuples()]
    return t.pivot_table(index="group", columns="slice", values="cell", aggfunc="first")[["all"] + list(ROLE_SLICES)]


def action_by_role(E, P) -> pd.DataFrame:
    rows = []
    for (arm, W, g, s), r in E["runs"].items():
        for mode in ("frozen", "online"):
            a, st = r[mode]["action"], r[mode]["state"]
            role = (st // 3) % 3
            x = {"arm": arm, "W": W, "gamma": g, "seed": s, "mode": mode}
            for k in range(-1, 3):
                m = np.ones(len(a), bool) if k < 0 else role == k
                sh = np.bincount(a[m], minlength=len(rl.ALPHAS)) / max(m.sum(), 1)
                lab = "all" if k < 0 else ROLE_NAMES[k]
                x[f"{lab}: α=0"] = round(float(sh[0]), 3)
                x[f"{lab}: mean α"] = round(float(rl.ALPHAS[a[m]].mean()), 4)
            x["all: α=0.4"] = round(float((a == len(rl.ALPHAS) - 1).mean()), 3)
            rows.append(x)
    t = pd.DataFrame(rows)
    return t


def b_stats(E, P) -> pd.DataFrame:
    ev = P["ev_rows"]
    h1 = (ev["horizon"] == 1).to_numpy()
    rows = []
    for (arm, W, g, s), r in E["runs"].items():
        for mode in ("frozen", "online"):
            b = b_rows(P, r[mode]["b"])
            rows.append({"arm": arm, "W": W, "gamma": g, "seed": s, "mode": mode, "mean b": b.mean(),
                         "share b≠0": (np.abs(b) > 1e-9).mean(), "mean b (h=1)": b[h1].mean(),
                         "mean p h=1": rl.sigmoid(rl.logit(ev["p_v2_long"].to_numpy()) + b)[h1].mean()})
    t = pd.DataFrame(rows)
    return t.groupby(["arm", "W", "gamma", "mode"]).agg(**{c: (c, "mean") for c in ("mean b", "share b≠0", "mean b (h=1)", "mean p h=1")},
                                                         **{"mean b seed sd": ("mean b", "std")}).reset_index()


def policy_json(E, P, configs) -> dict:
    out = {"alphas": rl.ALPHAS.tolist(), "fit_seasons": P["fit_seasons"],
           "state_index": "((count*3 + surprise)*3 + role)*3 + b_bucket; role 0=mostly sub,1=mixed,2=mostly starts",
           "configs": {}}
    for arm, (W, g) in configs.items():
        r0 = E["runs"][(arm, W, g, SEEDS[0])]
        d = {"evidence": ARMS[arm][0], "learner": ARMS[arm][1], "W": W, "gamma": g, "bins": r0["bins"].to_dict(),
             "centre": None if r0["centre"] is None else r0["centre"].to_dict(), "seeds": {}}
        for s in SEEDS:
            r = E["runs"][(arm, W, g, s)]
            d["seeds"][str(s)] = {"Q": np.round(r["Q"], 8).tolist(), "greedy_alpha": rl.ALPHAS[rl.greedy(r["Q"])].tolist(),
                                  "eval_visits": np.bincount(r["frozen"]["state"], minlength=rl.N_STATES).tolist(),
                                  "train_curve": r["curve"]}
        out["configs"][arm] = d
    return out


def heat(E, sel, path, title):
    a, W, g = sel["arm"], sel["W"], sel["gamma"]
    view = {"runs": {s: {"Q": rl.q_values(E["runs"][(a, W, g, s)]["Q"]), "frozen": E["runs"][(a, W, g, s)]["frozen"]}
                     for s in SEEDS}}
    B.heatmap(view, path, title)


def run_block(f, pf, cfg, fit_splits, eval_season, tag, label, Bn, eval_rounds=None, score_rounds=None, runs=None, P=None):
    sel = cfg["selected"]
    if P is None:
        P = B.prepare(f, pf, fit_splits, eval_season, cfg["k_long"], eval_rounds)
    E = experiment(P, sel, runs)
    lab = B.labels_2b(f)
    mask = None
    if score_rounds is not None:
        keyrounds = P["ev_rows"][KEY + ["round"]]

        def mask(pr):
            return pr.merge(keyrounds, on=KEY, how="left")["round"].isin(score_rounds).to_numpy()
    refs = refs_for(sel, E)
    res = evaluate_all(E, refs, lab, Bn, mask)
    E["preds"].to_parquet(PROC / f"preds_p2c_{tag}.parquet", index=False)
    for ref, r in res.items():
        r.to_csv(REPORTS / f"phase2c_{tag}_vs_{ref}.csv", index=False)
    md = [f"Fit seasons: {', '.join(P['fit_seasons'])} (rows per h: {P['n_fit']}). Evaluate: **{label}**.",
          f"Selected on validation at {cfg['selected_at']} (pre-registered {cfg['registered_at']}): "
          f"`{json.dumps({k: sel[k] for k in ('arm', 'evidence', 'learner', 'W', 'gamma', 'mode', 'seed')})}`. "
          f"Best (W, γ) per arm: `{json.dumps(sel['best_per_arm'])}`.",
          f"Training env: {len(P['env_tr'].d_dl):,} decisions in {P['env_tr'].n_episodes:,} player-seasons. "
          f"Eval env: {len(P['env_ev'].d_dl):,} decisions in {P['env_ev'].n_episodes:,} player-seasons.", "",
          "## Model versions", ""] + [f"- `{m}` → `{mv(m)}`" for m in E["preds"]["model"].unique()] + [""]
    md += ["## Comparisons", ""] + comparisons_md(res, E, sel)
    md += ["## Mean p vs observed rate, h=1 (RL: mean over seeds), all and by ex-ante role", "",
           mean_table(res["a_base_rate"], E).to_markdown(), ""]
    a = res["a_base_rate"]
    a = a[(a["slice"] == "all") & ~a["model"].str.contains(r"_s[1-4]$")]
    md += ["## Absolute metrics (all players; RL seed 0 only — all seeds are in the CSVs)", "",
           pd.DataFrame([{"model": x.model, "h": x.horizon, "n": x.n,
                          "log loss": f"{x.logloss:.4f} [{x.logloss_lo:.4f}, {x.logloss_hi:.4f}]",
                          "Brier": f"{x.brier:.4f}", "mean p": f"{x.mean_p:.4f}", "rate": f"{x.rate:.4f}",
                          "ECE": f"{x.ece:.4f}"} for x in a.itertuples()]).to_markdown(index=False), ""]
    if score_rounds is None:   # 2026-27: mean p vs rate on the scored rows is in the table above
        md += ["## Action distribution by role (state role bucket; share α=0 and mean α), evaluation season", "",
               action_by_role(E, P).groupby(["arm", "W", "gamma", "mode"]).mean(numeric_only=True)
               .drop(columns=["seed"]).round(3).to_markdown(), "",
               "## Mean b and mean p (evaluation rows, all h; mean over seeds)", "",
               b_stats(E, P).round(4).to_markdown(index=False), ""]
    return P, E, res, md


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_val(a) -> None:
    cfg = read_cfg()
    started = stamp()
    assert cfg["registered_at"] < started
    f, pf = P2.load()
    P = B.prepare(f, pf, ("train",), "2024-25", cfg["k_long"])
    base_ll = B.mean_ll(P, P["ev_rows"]["p_v2_long"].to_numpy())
    print(f"train env {len(P['env_tr'].d_dl)} decisions; val env {len(P['env_ev'].d_dl)}; v2_long b=0 {base_ll:.5f}", flush=True)
    diag = evidence_diag(P)
    fx = fixed_grid(P, base_ll)
    g, runs = grid(P)
    agg = agg_grid(g, base_ll)
    repro = e4_repro(P, agg, runs)
    print("E4 reproduction:", repro, flush=True)
    if not repro["all_equal"]:
        sys.exit("E4 arm does not reproduce E4 exactly; refusing to select")
    sel, crit = select(agg, repro, cfg)
    p_b0_h1 = float(P["ev_rows"].loc[P["ev_rows"]["horizon"] == 1, "p_v2_long"].mean())
    crit["3_mean_p_h1"]["v2_long_b0"] = p_b0_h1
    crit["3_mean_p_h1"]["diff"] = crit["3_mean_p_h1"]["value"] - p_b0_h1
    crit["3_mean_p_h1"]["pass"] = bool(abs(crit["3_mean_p_h1"]["diff"]) <= cfg["criteria"]["thresholds"]["mean_p_h1_abs_diff_max"])
    crit["all_pass"] = all(crit[k]["pass"] for k in ("1_beats_live", "2_mean_b", "3_mean_p_h1"))
    fr = fx[fx["evidence"] == "raw"].loc[fx[fx["evidence"] == "raw"]["mean_logloss"].idxmin()]
    fc = fx[fx["evidence"] == "centred"].loc[fx[fx["evidence"] == "centred"]["mean_logloss"].idxmin()]
    sel["fixed_raw"] = {"alpha": float(fr["alpha"]), "W": int(fr["W"])}
    sel["fixed_centred"] = {"alpha": float(fc["alpha"]), "W": int(fc["W"])}
    cfg["selected"] = sel
    cfg["selected_at"] = stamp()
    cfg["val"] = {"started": started, "e4_reproduction": repro, "criteria": crit, "v2_long_b0_val_ll": base_ll}
    CONFIG.write_text(json.dumps(cfg, indent=1))
    print(json.dumps({"selected": sel, "criteria": crit}, indent=1), flush=True)
    g.to_csv(REPORTS / "phase2c_val_grid_runs.csv", index=False)
    agg.to_csv(REPORTS / "phase2c_val_grid.csv", index=False)
    fx.to_csv(REPORTS / "phase2c_val_fixed.csv", index=False)
    diag.to_csv(REPORTS / "phase2c_evidence_val.csv", index=False)
    P, E, res, md = run_block(f, pf, cfg, ("train",), "2024-25", "val",
                              "validation 2024-25 (also the tuning set: optimistic)", a.B, runs=runs, P=P)
    head = [f"# Phase 2c validation (2024-25) — started {started}, generated {stamp()}", "",
            "**Label: 2024-25 is also the tuning set, and the chosen config is the best of 3 new arms × 9 (W, γ). "
            "These numbers are optimistic.** Pre-registered in `reports/phase2c_config.json` at "
            f"{cfg['registered_at']}.", "",
            "## E4 reproduction (arm e4 = raw evidence + Q-learning)", "", "`" + json.dumps(repro) + "`", "",
            "## Evidence diagnostics (b = 0; e does not depend on b)", "", diag.round(4).to_markdown(index=False), "",
            "## Fixed α grid on v2_long (Δ vs v2_long b=0 ×1000)", "", fx.round(5).to_markdown(index=False), "",
            "## RL grid (mean over 5 seeds; sd = sd of the seed log losses)", "",
            agg.round(5).to_markdown(index=False), "",
            "## Selection and live-switch criteria (pre-registered)", "",
            "`" + json.dumps(sel) + "`", "", pd.DataFrame(
                [{"criterion": k, **{kk: vv for kk, vv in v.items()}} for k, v in crit.items() if isinstance(v, dict)]
            ).to_markdown(index=False), "", f"**All criteria met: {crit['all_pass']}**", ""]
    (REPORTS / "phase2c_val.md").write_text("\n".join(head + md))
    (REPORTS / "phase2c_policy_val.json").write_text(json.dumps(policy_json(E, P, E["configs"])))
    heat(E, sel, REPORTS / "phase2c_policy_val.png",
         f"Phase 2c greedy α per state (arm {sel['arm']}, W={sel['W']}, γ={sel['gamma']:g}), trained on "
         f"{'+'.join(P['fit_seasons'])} (val run)")
    print("\n".join(head + md))


def cmd_2627(a) -> None:
    cfg = read_cfg(need_selected=True)
    led = json.loads(LEDGER_2627.read_text()) if LEDGER_2627.exists() else {"season": "2026-27", "phase": "2c", "checks": []}
    done = {r for c in led["checks"] for r in c["rounds"]}
    f, pf = P2.load()
    have = sorted(f.loc[(f["season"] == "2026-27") & f["appeared"], "round"].unique().tolist())
    rounds_all = [r for r in have if r <= a.through_gw]
    new = [r for r in rounds_all if r not in done]
    if not new:
        sys.exit(f"no 2026-27 GWs ≤ {a.through_gw} left unscored by Phase 2c (already scored: {sorted(done)})")
    seen = [r for r in new if r <= SEEN_ONCE_THROUGH]
    untouched = [r for r in new if r > SEEN_ONCE_THROUGH]
    parts = []
    if seen:
        parts.append(f"2026-27 GW{seen[0]}–{seen[-1]}, seen once")
    if untouched:
        parts.append(f"2026-27 GW{untouched[0]}–{untouched[-1]}, untouched")
    label = " + ".join(parts)
    tag = f"2627_gw{new[0]}-{new[-1]}"
    chk = {"n": len(led["checks"]) + 1, "rounds": new, "label": label, "started": stamp(),
           "selected_at": cfg["selected_at"], "report": f"reports/phase2c_{tag}.md"}
    led["checks"].append(chk)
    LEDGER_2627.write_text(json.dumps(led, indent=1))       # logged BEFORE any label is read
    P, E, res, md = run_block(f, pf, cfg, ("train", "val", "test"), "2026-27", tag, label, a.B,
                              eval_rounds=rounds_all, score_rounds=new)
    chk["finished"] = stamp()
    LEDGER_2627.write_text(json.dumps(led, indent=1))
    sel = cfg["selected"]
    r0 = E["runs"][(sel["arm"], sel["W"], sel["gamma"], LIVE_SEED)]
    (REPORTS / f"phase2c_policy_{tag}.json").write_text(json.dumps(policy_json(E, P, {sel["arm"]: (sel["W"], sel["gamma"])})))
    ev = P["ev_rows"]
    sc = ev["round"].isin(new).to_numpy()
    b = b_rows(P, r0[sel["mode"]]["b"])
    md += [f"Chosen config, seed {LIVE_SEED}, scored rows: mean b {b[sc].mean():+.4f}; share b≠0 {(np.abs(b[sc]) > 1e-9).mean():.3f}.", ""]
    card = live_card_path(cfg)
    if card.exists():
        Qc = np.array(json.loads(card.read_text())["rl"]["Q"])
        md += [f"Live card `{card.name}` Q equals this run's seed {LIVE_SEED}: **{np.allclose(Qc, r0['Q'], atol=1e-9)}**", ""]
    head = [f"# Phase 2c 2026-27 check — {label} — started {chk['started']}, finished {chk['finished']}", "",
            "Everything fit on 2022-23 GW16+ … 2025-26 (the live fit). The agent simulates the whole 2026-27 season so far "
            f"(GW {rounds_all[0]}–{rounds_all[-1]}); only GW {new[0]}–{new[-1]} are scored, and Phase 2c scores each 2026-27 "
            "row at most once (ledger `reports/phase2c_2627_ledger.json`). GW1–11 were scored once before, by Phase 2b's "
            "check, so they are labelled \"seen once\"; GW12+ are untouched.", ""]
    (REPORTS / f"phase2c_{tag}.md").write_text("\n".join(head + md))
    print("\n".join(head + md))


# ----------------------------------------------------------------------------
# Live card
# ----------------------------------------------------------------------------

def live_version(cfg) -> str:
    s = cfg["selected"]
    lt = {"q": "q", "double_q": "dq"}[s["learner"]]
    return f"p2c.rl_{s['mode']}.v2_long.{FEATURES_VERSION}.ev-{s['evidence']}.{lt}.fit2526"


def live_card_path(cfg) -> Path:
    return MODELS_DIR / f"{live_version(cfg)}.json"


def cmd_live_card(a) -> None:
    cfg = read_cfg(need_selected=True)
    sel = cfg["selected"]
    if not cfg["val"]["criteria"]["all_pass"]:
        sys.exit("the pre-registered live-switch criteria were NOT met on validation; no live card")
    f, pf = P2.load()
    from models import v2_long
    app = f[f["appeared"]]
    fitrows = app[app["split"].isin(("train", "val", "test"))]
    k = cfg["k_long"]
    M = B.fit_h(lambda: v2_long(k), fitrows)
    P = B.prepare(f, pf, ("train", "val", "test"), "2026-27", k)
    for h in M:
        assert np.allclose(M[h].lr.coef_, P["M"]["v2_long"][h].lr.coef_)
    W, g, s = sel["W"], sel["gamma"], sel["seed"]
    bins = rl.fit_bins(P["env_tr"], W)
    centre = rl.fit_centre(P["env_tr"], W, bins, CENTRE_METHOD) if sel["evidence"] == "centred" else None
    Q, curve = rl.train_q(P["env_tr"], W, bins, g, s, PASSES, EPS_START, EPS_END, LR, learner=sel["learner"], centre=centre)
    st = rl.evidence_stats(P["env_tr"], W, centre)
    import features as F
    card = {"model_version": live_version(cfg), "created_at": stamp(),
            "decision": "D15 (Phase 2c: recentred evidence + double Q; switched only because the pre-registered "
                        "validation criteria were met)",
            "base": {"name": "v2_long", "features": F.FEATURE_COLS_V2_LONG, "k_long": k,
                     "fit_seasons": "2022-23 GW16+ .. 2025-26 (train+val+test, minutes>0)",
                     "fit_rows": {str(h): int((fitrows["horizon"] == h).sum()) for h in M},
                     "horizons": {str(h): {"intercept": float(m.lr.intercept_[0]),
                                           "coef_std": [float(x) for x in m.lr.coef_[0]],
                                           "scaler_mean": [float(x) for x in m.scaler.mean_],
                                           "scaler_scale": [float(x) for x in m.scaler.scale_]} for h, m in M.items()}},
            "rl": {"mode": sel["mode"], "seed": s, "W": W, "gamma": g, "aux": B.AUX, "bins": bins.to_dict(),
                   "evidence": sel["evidence"], "centre": None if centre is None else centre.to_dict(),
                   "centre_method": CENTRE_METHOD if centre is not None else None,
                   "learner": sel["learner"],
                   "Q": Q.tolist(), "Q_shape": list(Q.shape), "alphas": rl.ALPHAS.tolist(), "lr": LR,
                   "eps_online": EPS_ONLINE, "online_rng_seed": 1000 + s, "train_curve": curve,
                   "train_env": {"decisions": int(len(P["env_tr"].d_dl)), "episodes": int(P["env_tr"].n_episodes),
                                 "evidence_stats": st}},
            "config": {k_: cfg[k_] for k_ in ("registered_at", "selected_at", "selected")} | {"criteria": cfg["val"]["criteria"]}}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = live_card_path(cfg)
    if path.exists() and not a.overwrite:
        old = json.loads(path.read_text())
        ok = np.allclose(np.array(old["rl"]["Q"]), Q, atol=1e-9) and all(
            np.allclose(old["base"]["horizons"][h]["coef_std"], card["base"]["horizons"][h]["coef_std"], atol=1e-6)
            for h in card["base"]["horizons"]) and old["rl"]["centre"] == card["rl"]["centre"]
        if not ok:
            sys.exit(f"{path.name}: refit differs from the frozen card; bump the version instead of overwriting")
        print(f"{path.name}: refit matches the frozen card")
        return
    # the Q-table must equal the 2026-27 check's seed-0 run (same fit, same env)
    pol = sorted(REPORTS.glob("phase2c_policy_2627_gw*.json"))
    if pol:
        d = json.loads(pol[0].read_text())["configs"][sel["arm"]]
        assert np.array_equal(np.round(Q, 8), np.array(d["seeds"][str(s)]["Q"])), "card Q differs from the 2026-27 check"
        assert (None if centre is None else centre.to_dict()) == d["centre"]
        print(f"Q-table and centring constants equal {pol[0].name} (seed {s})")
    path.write_text(json.dumps(card, indent=1))
    print(f"wrote {path.relative_to(ROOT)}: arm {sel['arm']}, W={W}, γ={g}, mode={sel['mode']}, seed {s}; "
          f"centre {card['rl']['centre']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    v = sub.add_parser("val"); v.add_argument("--B", type=int, default=2000)
    c = sub.add_parser("check-2627"); c.add_argument("--B", type=int, default=2000)
    c.add_argument("--through-gw", type=int, required=True, help="last 2026-27 GW whose outcomes are final (data_checked)")
    lc = sub.add_parser("live-card"); lc.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    {"register": cmd_register, "val": cmd_val, "check-2627": cmd_2627, "live-card": cmd_live_card}[a.cmd](a)


if __name__ == "__main__":
    main()
