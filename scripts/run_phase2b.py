#!/usr/bin/env python3
"""Phase 2b: base model v2 (E3) + RL redesigned on a long-run base (E4, D13).

    .venv/bin/python scripts/run_phase2b.py val
        fit on train (2022-23 GW16+, 2023-24) -> evaluate 2024-25; tune; freeze reports/phase2b_config.json
    .venv/bin/python scripts/run_phase2b.py final-test --confirm-reuse-test D12
        fit on train+val -> evaluate 2025-26 (THIRD use of that season, D12; refuses a 4th)
    .venv/bin/python scripts/run_phase2b.py check-2627 --through-gw 11
        fit on train+val+test -> evaluate 2026-27 GWs never scored before (untouched check)
    .venv/bin/python scripts/run_phase2b.py live-card
        fit the live models (v2-long + Q-table) on every labelled row through 2025-26 and
        freeze them in forecasts/models/ (D14)

Plain-language summary
----------------------
* E3 builds two new base models. ``v2_short`` = the Phase 1 features plus expected minutes
  per appearance and expected xG for the match. ``v2_long`` = long-run rates only (last 38
  appearances, heavily shrunk) plus team/opponent/home/position/playing time: it does NOT
  react to recent scoring form.
* E4 puts the RL agent on top of ``v2_long``, so the agent is the only component that
  reacts to recent form (fixes M1, the double count). State = evidence count x surprise x
  ROLE (mostly sub / mixed / mostly starts) x b bucket. Everything else as in D9.
* Comparisons: (i) base rate, (ii) v2_short (best supervised), (iii) v2_long with b = 0,
  (iv) v2_long + best fixed alpha, (v) v2_long + RL frozen, (vi) v2_long + RL online.
  Headline: does (v) beat (ii)?
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import rl  # noqa: E402
import run_phase2 as P2  # noqa: E402
from evaluate import KEY, SLICES, evaluate, labels, reliability  # noqa: E402
from models import BaseRate, PooledLR, v2_long, v2_short  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PROC = F.PROC
CONFIG = REPORTS / "phase2b_config.json"
LEDGER = REPORTS / "test_season_uses.json"
LEDGER_2627 = REPORTS / "phase2b_2627_ledger.json"
MODELS_DIR = ROOT / "forecasts" / "models"
FEATURES_VERSION = "feat-v2"

K_GRID = (2.5, 5.0, 10.0, 20.0)  # long-run shrinkage (pseudo-90s) for v2_long, tuned on 2024-25
AUX = "start_rate"               # role
W_GRID, GAMMA_GRID, FIXED_ALPHAS, SEEDS = P2.W_GRID, P2.GAMMA_GRID, P2.FIXED_ALPHAS, P2.SEEDS
PASSES, LR, EPS_START, EPS_END, EPS_ONLINE = P2.PASSES, P2.LR, P2.EPS_START, P2.EPS_END, P2.EPS_ONLINE
LIVE_SEED = 0                    # fixed before any test look (D14): seed 0 drives the live policy
MAX_TEST_USES = 3                # D12: a 4th use of 2025-26 needs a new decision AND a code change
REUSE_TOKEN = "D12"
SLICES_E = ("all", "starters", "subs", "newcomers")
# Ex-ANTE role (known at the deadline): shrunk start rate over the last 10 squad rows.
# "starters"/"subs" above are ex POST (did he actually start this match?), so a model that
# cannot know the lineup will always look too high on subs and too low on starters there.
ROLE_EDGES = (1 / 3, 2 / 3)
SLICES_2B = dict(SLICES, role_sub_exante=lambda d: d["start_rate"].to_numpy() < ROLE_EDGES[0],
                 role_mixed_exante=lambda d: (d["start_rate"].to_numpy() >= ROLE_EDGES[0]) & (d["start_rate"].to_numpy() <= ROLE_EDGES[1]),
                 role_start_exante=lambda d: d["start_rate"].to_numpy() > ROLE_EDGES[1])
ROLE_SLICES = ("role_sub_exante", "role_mixed_exante", "role_start_exante")


def labels_2b(f: pd.DataFrame) -> pd.DataFrame:
    lab = labels(f)
    return lab.merge(f.loc[f["appeared"], KEY + ["start_rate"]], on=KEY, how="left")


def mv(name: str) -> str:
    return f"p2b.{name}.{FEATURES_VERSION}"


def stamp() -> str:
    return f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"


# ----------------------------------------------------------------------------
# Models per horizon
# ----------------------------------------------------------------------------

def fit_h(factory, rows: pd.DataFrame) -> dict:
    return {h: factory().fit(rows[rows["horizon"] == h]) for h in sorted(rows["horizon"].unique())}


def pred_h(models: dict, rows: pd.DataFrame) -> np.ndarray:
    p = np.full(len(rows), np.nan)
    for h, m in models.items():
        sel = (rows["horizon"] == h).to_numpy()
        if sel.any():
            p[sel] = m.predict(rows[sel])
    return p


def env_tables(f, pf, pb: pd.Series, slot_mask: pd.Series, max_season: str):
    """apps: h=1 appearances up to max_season with p_base; slots: h=1 targets with the role feature."""
    h1 = f[(f["horizon"] == 1) & (f["season"] <= max_season)]
    apps = h1[h1["appeared"]][["code", "season", "fixture", "round", "kickoff_time", "y"]].copy()
    apps["pb"] = pb.reindex(apps.index).to_numpy()
    if apps["pb"].isna().any():
        raise ValueError("missing p_base for an appearance in the evidence pool")
    apps = apps.merge(pf.rename(columns={"expected_goals": "xg"}), on=["season", "fixture", "code"], how="left")
    slots = f[(f["horizon"] == 1) & slot_mask][["code", "season", "round", "deadline", "prior_apps", AUX]]
    return apps, slots


def prepare(f, pf, fit_splits, eval_season: str, k_long: float, eval_rounds=None) -> dict:
    """Base models (E3) + the two RL environments (E4) for one fit -> evaluate split.

    Training env p_base is OUT-OF-FOLD (leave one fit season out), as in D9.
    eval_rounds: restrict the evaluation season to these rounds (2026-27 check)."""
    app = f[f["appeared"]]
    fitrows = app[app["split"].isin(fit_splits)]
    fit_seasons = sorted(fitrows["season"].unique())
    in_eval = (f["season"] == eval_season) & (f["split"] != "other")
    if eval_rounds is not None:
        in_eval &= f["round"].isin(eval_rounds)
    M = {"a_base_rate": fit_h(BaseRate, fitrows), "c_pooled_lr": fit_h(PooledLR, fitrows),
         "v2_short": fit_h(v2_short, fitrows), "v2_long": fit_h(lambda: v2_long(k_long), fitrows)}
    ev = app[in_eval.reindex(app.index)].copy()
    for name, m in M.items():
        ev[f"p_{name}"] = pred_h(m, ev)
    pool = app[app["season"] <= eval_season]
    pb_eval = pd.Series(pred_h(M["v2_long"], pool), index=pool.index)
    pool_tr = app[app["season"] <= fit_seasons[-1]]
    pb_tr = pd.Series(np.nan, index=pool_tr.index)
    for s in fit_seasons:
        Ms = fit_h(lambda: v2_long(k_long), fitrows[fitrows["season"] != s])
        sel = pool_tr["season"] == s
        pb_tr[sel] = pred_h(Ms, pool_tr[sel])
    h1 = f["horizon"] == 1
    apps_tr, slots_tr = env_tables(f, pf, pb_tr[pool_tr["horizon"] == 1], f["split"].isin(fit_splits) & h1,
                                   fit_seasons[-1])
    apps_ev, slots_ev = env_tables(f, pf, pb_eval[pool["horizon"] == 1], in_eval & h1, eval_season)
    env_tr = rl.build_env(apps_tr, slots_tr, sorted(slots_tr["season"].unique()), aux_col=AUX)
    env_ev = rl.build_env(apps_ev, slots_ev, [eval_season], aux_col=AUX)
    return {"M": M, "env_tr": env_tr, "env_ev": env_ev, "ev_rows": ev, "fit_seasons": fit_seasons,
            "eval_season": eval_season, "k_long": k_long,
            "n_fit": {int(h): int((fitrows["horizon"] == h).sum()) for h in M["v2_long"]}}


def apply_b(P, b_dec):
    ev = P["ev_rows"]
    b = rl.b_for_rows(P["env_ev"], b_dec, ev)
    return rl.sigmoid(rl.logit(ev["p_v2_long"].to_numpy()) + b)


def mean_ll(P, p) -> float:
    ev = P["ev_rows"]
    return float(np.mean([P2.logloss(ev.loc[ev["horizon"] == h, "y"].to_numpy(), p[(ev["horizon"] == h).to_numpy()])
                          for h in sorted(ev["horizon"].unique())]))


def run_rl(P, W, gamma, seed):
    bins = rl.fit_bins(P["env_tr"], W)
    Q, curve = rl.train_q(P["env_tr"], W, bins, gamma, seed, PASSES, EPS_START, EPS_END, LR)
    fz = rl.simulate(P["env_ev"], W, bins, "frozen", Q=Q.copy())
    on = rl.simulate(P["env_ev"], W, bins, "online", Q=Q.copy(), eps=EPS_ONLINE, lr=LR, gamma=gamma,
                     rng=np.random.default_rng(1000 + seed))
    return {"Q": Q, "curve": curve, "frozen": fz, "online": on, "bins": bins}


# ----------------------------------------------------------------------------
# E3 tuning + E4 tuning (validation only)
# ----------------------------------------------------------------------------

def tune_k(f, pf) -> tuple[float, pd.DataFrame]:
    app = f[f["appeared"]]
    tr, va = app[app["split"] == "train"], app[app["split"] == "val"]
    rows = []
    for k in K_GRID:
        p = pred_h(fit_h(lambda: v2_long(k), tr), va)
        rows.append({"k_long": k, "mean_logloss": float(np.mean(
            [P2.logloss(va.loc[va["horizon"] == h, "y"].to_numpy(), p[(va["horizon"] == h).to_numpy()]) for h in (1, 2, 3)]))})
    t = pd.DataFrame(rows)
    return float(t.loc[t["mean_logloss"].idxmin(), "k_long"]), t


def tune_rl(P) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    base_ll = mean_ll(P, P["ev_rows"]["p_v2_long"].to_numpy())
    fx = []
    for W in W_GRID:
        bins = rl.fit_bins(P["env_tr"], W)
        for a in FIXED_ALPHAS:
            p = apply_b(P, rl.simulate(P["env_ev"], W, bins, "fixed", alpha_fixed=a)["b"])
            fx.append({"W": W, "alpha": a, "mean_logloss": mean_ll(P, p), "vs_b0_x1000": (mean_ll(P, p) - base_ll) * 1000})
    fx = pd.DataFrame(fx)
    rows = []
    for W in W_GRID:
        for g in GAMMA_GRID:
            for s in SEEDS:
                r = run_rl(P, W, g, s)
                rows.append({"W": W, "gamma": g, "seed": s,
                             "frozen_ll": mean_ll(P, apply_b(P, r["frozen"]["b"])),
                             "online_ll": mean_ll(P, apply_b(P, r["online"]["b"])),
                             "frac_alpha0": float((r["frozen"]["action"] == 0).mean())})
                print(f"  W={W} gamma={g} seed={s}: frozen {rows[-1]['frozen_ll']:.5f} "
                      f"online {rows[-1]['online_ll']:.5f}", flush=True)
    rg = pd.DataFrame(rows)
    agg = rg.groupby(["W", "gamma"]).agg(frozen_ll=("frozen_ll", "mean"), frozen_sd=("frozen_ll", "std"),
                                         online_ll=("online_ll", "mean"), online_sd=("online_ll", "std"),
                                         frac_alpha0=("frac_alpha0", "mean")).reset_index()
    agg["frozen_vs_b0_x1000"] = (agg["frozen_ll"] - base_ll) * 1000
    agg["online_vs_b0_x1000"] = (agg["online_ll"] - base_ll) * 1000
    bf = fx.loc[fx["mean_logloss"].idxmin()]
    br = agg.loc[agg["frozen_ll"].idxmin()]
    live_mode = "online" if br["online_ll"] < br["frozen_ll"] else "frozen"
    cfg = {"k_long": P["k_long"],
           "fixed": {"alpha": float(bf["alpha"]), "W": int(bf["W"])},
           "rl": {"W": int(br["W"]), "gamma": float(br["gamma"])},
           "live": {"mode": live_mode, "seed": LIVE_SEED,
                    "why": f"mean validation log loss at the chosen W/gamma over 5 seeds: frozen {br['frozen_ll']:.5f}, "
                           f"online {br['online_ll']:.5f}"},
           "selection_metric": "mean 2024-25 validation log loss over h=1..3 (RL: mean over 5 seeds, frozen policy)",
           "chosen_at": stamp(),
           "constants": {"alphas": rl.ALPHAS.tolist(), "b_clip": rl.B_CLIP, "e_clip": rl.E_CLIP,
                         "b_near0": rl.B_NEAR0, "passes": PASSES, "lr": LR, "eps": [EPS_START, EPS_END],
                         "eps_online": EPS_ONLINE, "seeds": list(SEEDS), "aux": AUX}}
    return cfg, fx, agg


# ----------------------------------------------------------------------------
# Experiment with a frozen config
# ----------------------------------------------------------------------------

def experiment(P, cfg) -> dict:
    ev = P["ev_rows"]
    preds = [ev[KEY].assign(model="a_base_rate", p=ev["p_a_base_rate"].to_numpy()),
             ev[KEY].assign(model="c_pooled_lr_v1", p=ev["p_c_pooled_lr"].to_numpy()),
             ev[KEY].assign(model="v2_short", p=ev["p_v2_short"].to_numpy()),
             ev[KEY].assign(model="v2_long_b0", p=ev["p_v2_long"].to_numpy())]
    Wf, af = cfg["fixed"]["W"], cfg["fixed"]["alpha"]
    fx = rl.simulate(P["env_ev"], Wf, rl.fit_bins(P["env_tr"], Wf), "fixed", alpha_fixed=af)
    fname = f"v2_long_fixed_a{af:g}_w{Wf}"
    preds.append(ev[KEY].assign(model=fname, p=apply_b(P, fx["b"])))
    W, g = cfg["rl"]["W"], cfg["rl"]["gamma"]
    runs = {}
    for s in SEEDS:
        runs[s] = run_rl(P, W, g, s)
        for mode in ("frozen", "online"):
            preds.append(ev[KEY].assign(model=f"v2_long_rl_{mode}_s{s}", p=apply_b(P, runs[s][mode]["b"])))
    return {"preds": pd.concat(preds, ignore_index=True), "runs": runs, "fixed": fx, "fixed_name": fname,
            "W": W, "gamma": g}


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def fmt_ci(x, lo, hi, scale=1000, d=2):
    return f"{x*scale:+.{d}f} [{lo*scale:+.{d}f}, {hi*scale:+.{d}f}]"


def e3_tables(res_a: pd.DataFrame, res_s: pd.DataFrame, models) -> list[str]:
    md = []
    r = res_a[res_a["model"].isin(models) & res_a["slice"].isin(SLICES_E)]
    t = r.assign(cell=[f"{x.logloss:.4f} ({fmt_ci(x.d_logloss, x.d_logloss_lo, x.d_logloss_hi, d=1)})"
                       for x in r.itertuples()])
    md += ["Log loss (Δ vs base rate ×1000 [95% CI])", "",
           t.pivot_table(index=["horizon", "model"], columns="slice", values="cell", aggfunc="first")
           [list(SLICES_E)].to_markdown(), ""]
    r = res_s[res_s["model"].isin(models) & (res_s["model"] != "v2_short") & res_s["slice"].isin(SLICES_E)]
    t = r.assign(cell=[fmt_ci(x.d_logloss, x.d_logloss_lo, x.d_logloss_hi) for x in r.itertuples()])
    md += ["Paired Δlog loss vs v2_short ×1000 [95% CI] (negative = better than v2_short)", "",
           t.pivot_table(index=["horizon", "model"], columns="slice", values="cell", aggfunc="first")
           [list(SLICES_E)].to_markdown(), ""]
    r = res_a[res_a["model"].isin(models) & res_a["slice"].isin(["starters", "subs"] + list(ROLE_SLICES))]
    t = r.assign(cell=[f"{x.mean_p:.3f} vs {x.rate:.3f} (n={x.n})" for x in r.itertuples()])
    md += ["Calibration by role: mean predicted p vs observed rate. `starters`/`subs` = did he start THIS match "
           "(ex post, unknowable at the deadline); `role_*_exante` = start-rate band known at the deadline "
           f"(< {ROLE_EDGES[0]:.2f} / middle / > {ROLE_EDGES[1]:.2f})", "",
           t.pivot_table(index=["horizon", "model"], columns="slice", values="cell", aggfunc="first")
           [["starters", "subs"] + list(ROLE_SLICES)].to_markdown(), ""]
    r = res_s[res_s["model"].isin(models) & (res_s["model"] != "v2_short") & res_s["slice"].isin(ROLE_SLICES)]
    t = r.assign(cell=[fmt_ci(x.d_logloss, x.d_logloss_lo, x.d_logloss_hi) for x in r.itertuples()])
    md += ["Paired Δlog loss vs v2_short ×1000 by ex-ante role", "",
           t.pivot_table(index=["horizon", "model"], columns="slice", values="cell", aggfunc="first")
           [list(ROLE_SLICES)].to_markdown(), ""]
    return md


def reliability_md(ev: pd.DataFrame, lab: pd.DataFrame, models) -> list[str]:
    d = ev[ev["horizon"] == 1]   # ev already carries `started` (ex post; slice only)
    md = []
    for col, name in models:
        for sl, m in (("starters", d["started"] == 1), ("subs", d["started"] == 0)):
            t = reliability(d.loc[m, "y"], d.loc[m, col]).round(3)
            md += [f"Reliability, h=1, {name}, {sl}", "", t.to_markdown(index=False), ""]
    return md


def headline(res_by_ref: dict, rows) -> pd.DataFrame:
    """rows: (label, model prefix or name, ref). Mean over seeds, seed range of point estimates,
    and how many seeds' CIs exclude 0 on each side."""
    out = []
    for label, prefix, ref in rows:
        res = res_by_ref[ref]
        r = res[res["model"].str.startswith(prefix) & res["slice"].isin(SLICES_E + ROLE_SLICES)]
        for (h, sl), g in r.groupby(["horizon", "slice"]):
            n = len(g)
            x = {"comparison": label, "h": h, "slice": sl, "n_rows": int(g["n"].iloc[0])}
            if n == 1:
                x["Δlog loss ×1000 [95% CI]"] = fmt_ci(g["d_logloss"].iloc[0], g["d_logloss_lo"].iloc[0], g["d_logloss_hi"].iloc[0])
                x["ΔBrier ×1000 [95% CI]"] = fmt_ci(g["d_brier"].iloc[0], g["d_brier_lo"].iloc[0], g["d_brier_hi"].iloc[0], d=3)
            else:
                x["Δlog loss ×1000 [95% CI]"] = (f"mean {g['d_logloss'].mean()*1000:+.2f}; seeds "
                                                 f"[{g['d_logloss'].min()*1000:+.2f}, {g['d_logloss'].max()*1000:+.2f}]; "
                                                 f"CI<0: {int((g['d_logloss_hi'] < 0).sum())}/{n}, "
                                                 f"CI>0: {int((g['d_logloss_lo'] > 0).sum())}/{n}")
                x["ΔBrier ×1000 [95% CI]"] = f"mean {g['d_brier'].mean()*1000:+.3f}"
            out.append(x)
    return pd.DataFrame(out)


def per_seed(res: pd.DataFrame, prefix: str) -> str:
    r = res[res["model"].str.startswith(prefix) & (res["slice"] == "all")]
    r = r.assign(ci=[fmt_ci(x.d_logloss, x.d_logloss_lo, x.d_logloss_hi) for x in r.itertuples()])
    return r.pivot_table(index="model", columns="horizon", values="ci", aggfunc="first").to_markdown()


def action_table(E) -> pd.DataFrame:
    rows = {}
    for s, r in E["runs"].items():
        for mode in ("frozen", "online"):
            a = r[mode]["action"]
            rows[f"rl_{mode}_s{s}"] = np.bincount(a, minlength=len(rl.ALPHAS)) / len(a)
    return pd.DataFrame(rows, index=[f"α={x:g}" for x in rl.ALPHAS]).T.round(3)


def visit_table(E, P) -> pd.DataFrame:
    """Visits per state cell (training env, last pass under the trained policy is not stored, so
    we report the evaluation-season visits under the frozen seed-0 policy and the train-env visits
    under the b=0 reference, which is policy-independent except for the b bucket)."""
    s0 = E["runs"][SEEDS[0]]
    lab = ["low", "mid", "high"]
    role = ["mostly sub", "mixed", "mostly starts"]
    bl = ["down", "≈0", "up"]
    v = np.bincount(s0["frozen"]["state"], minlength=rl.N_STATES)
    rows = []
    for i in range(rl.N_STATES):
        c, rem = divmod(i, 27); s_, rem = divmod(rem, 9); t, bb = divmod(rem, 3)
        rows.append({"state": i, "evidence count": lab[c], "surprise": lab[s_], "role": role[t], "b": bl[bb],
                     "eval visits (frozen s0)": int(v[i]),
                     "greedy α s0": float(rl.ALPHAS[s0["Q"][i].argmax()]),
                     "greedy α (median of seeds)": float(np.median([rl.ALPHAS[E["runs"][s]["Q"][i].argmax()] for s in SEEDS]))})
    return pd.DataFrame(rows)


def policy_json(E, P) -> dict:
    out = {"alphas": rl.ALPHAS.tolist(), "W": E["W"], "gamma": E["gamma"], "fit_seasons": P["fit_seasons"],
           "state_index": "((count*3 + surprise)*3 + role)*3 + b_bucket; role 0=mostly sub,1=mixed,2=mostly starts",
           "bins": E["runs"][SEEDS[0]]["bins"].to_dict(), "seeds": {}}
    for s, r in E["runs"].items():
        out["seeds"][str(s)] = {"Q": np.round(r["Q"], 8).tolist(), "greedy_alpha": rl.ALPHAS[r["Q"].argmax(1)].tolist(),
                                "eval_visits": np.bincount(r["frozen"]["state"], minlength=rl.N_STATES).tolist(),
                                "train_curve": r["curve"]}
    return out


def heatmap(E, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = list(E["runs"])
    G = np.stack([rl.ALPHAS[E["runs"][s]["Q"].argmax(1)] for s in seeds])
    med = np.median(G, axis=0)
    agree = (G == med).mean(0)
    visits = np.bincount(E["runs"][seeds[0]]["frozen"]["state"], minlength=rl.N_STATES)
    M = np.zeros((9, 9)); A = np.zeros((9, 9)); V = np.zeros((9, 9))
    for i in range(rl.N_STATES):
        c, rem = divmod(i, 27); s_, rem = divmod(rem, 9); t, bb = divmod(rem, 3)
        M[c * 3 + s_, t * 3 + bb] = med[i]; A[c * 3 + s_, t * 3 + bb] = agree[i]; V[c * 3 + s_, t * 3 + bb] = visits[i]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.4)
    lab = ["low", "mid", "high"]
    role = ["sub", "mixed", "starter"]
    ax.set_yticks(range(9), [f"count {lab[c]} · surprise {lab[s]}" for c in range(3) for s in range(3)], fontsize=8)
    ax.set_xticks(range(9), [f"role {role[t]}\nb {['down', '≈0', 'up'][b]}" for t in range(3) for b in range(3)], fontsize=7)
    for r_ in range(9):
        for c_ in range(9):
            ax.text(c_, r_, f"{M[r_, c_]:g}\n{int(A[r_, c_]*len(seeds))}/{len(seeds)}\nn={int(V[r_, c_])}",
                    ha="center", va="center", fontsize=6, color="black" if M[r_, c_] < 0.25 else "white")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="greedy α (median over seeds)", shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_all(E, lab, B, score_mask=None) -> dict:
    preds = E["preds"]
    if score_mask is not None:
        preds = preds[score_mask(preds)]
    refs = {"a_base_rate": None, "v2_short": None, "v2_long_b0": None, E["fixed_name"]: None}
    return {ref: evaluate(preds, ref=ref, lab=lab, B=B, slices=SLICES_2B) for ref in refs}


def e4_md(res: dict, E, cfg, label: str) -> list[str]:
    fixed = E["fixed_name"]
    rows = [("(v) RL frozen vs (ii) v2_short  [HEADLINE]", "v2_long_rl_frozen", "v2_short"),
            ("(vi) RL online vs (ii) v2_short", "v2_long_rl_online", "v2_short"),
            ("(v) RL frozen vs (iv) best fixed α", "v2_long_rl_frozen", fixed),
            ("(v) RL frozen vs (iii) v2_long b=0", "v2_long_rl_frozen", "v2_long_b0"),
            ("(vi) RL online vs (iii) v2_long b=0", "v2_long_rl_online", "v2_long_b0"),
            ("(iv) best fixed α vs (iii) v2_long b=0", fixed, "v2_long_b0"),
            ("(iii) v2_long b=0 vs (ii) v2_short", "v2_long_b0", "v2_short"),
            ("(ii) v2_short vs (i) base rate", "v2_short", "a_base_rate"),
            ("Phase 1 (c) v1 vs (ii) v2_short", "c_pooled_lr_v1", "v2_short")]
    md = [f"## E4 comparisons — {label}", "",
          "Δ = model − reference; negative = the model is better. RL rows: mean over 5 seeds, range of the seed "
          "point estimates, and how many seeds' paired 95% CIs lie entirely below / above 0.", "",
          headline(res, rows).to_markdown(index=False), "",
          "### Per-seed paired CIs, RL frozen vs v2_short (all players, Δlog loss ×1000)", "",
          per_seed(res["v2_short"], "v2_long_rl_frozen"), "",
          "### Per-seed paired CIs, RL online vs v2_short", "", per_seed(res["v2_short"], "v2_long_rl_online"), "",
          "### Per-seed paired CIs, RL frozen vs v2_long b=0", "", per_seed(res["v2_long_b0"], "v2_long_rl_frozen"), "",
          "### Per-seed paired CIs, RL frozen vs best fixed α", "", per_seed(res[fixed], "v2_long_rl_frozen"), "",
          "### Absolute metrics (all players)", ""]
    a = res["a_base_rate"]
    a = a[a["slice"] == "all"]
    md += [pd.DataFrame([{"model": x.model, "h": x.horizon, "n": x.n, "log loss": f"{x.logloss:.4f} [{x.logloss_lo:.4f}, {x.logloss_hi:.4f}]",
                          "Brier": f"{x.brier:.4f}", "mean p": f"{x.mean_p:.3f}", "rate": f"{x.rate:.3f}", "ECE": f"{x.ece:.4f}"}
                         for x in a.itertuples()]).to_markdown(index=False), "",
           "### Action distribution in the evaluation season (share of decisions)", "", action_table(E).to_markdown(), ""]
    return md


def save_preds(E, P, tag):
    E["preds"].to_parquet(PROC / f"preds_p2b_{tag}.parquet", index=False)


def run_block(f, pf, cfg, fit_splits, eval_season, tag, label, B, eval_rounds=None, score_rounds=None) -> tuple:
    P = prepare(f, pf, fit_splits, eval_season, cfg["k_long"], eval_rounds)
    E = experiment(P, cfg)
    lab = labels_2b(f)
    mask = None
    if score_rounds is not None:
        keyrounds = P["ev_rows"][KEY + ["round"]]
        def mask(pr):  # noqa: E306
            m = pr.merge(keyrounds, on=KEY, how="left")["round"].isin(score_rounds).to_numpy()
            return m
    res = evaluate_all(E, lab, B, mask)
    save_preds(E, P, tag)
    for ref, r in res.items():
        r.to_csv(REPORTS / f"phase2b_{tag}_vs_{ref}.csv", index=False)
    md = [f"Fit seasons: {', '.join(P['fit_seasons'])} (rows per h: {P['n_fit']}). Evaluate: {label}.",
          f"Config (frozen on validation at {cfg['chosen_at']}): v2_long k_long={cfg['k_long']:g}; fixed α={cfg['fixed']['alpha']:g}, "
          f"W={cfg['fixed']['W']}; RL W={cfg['rl']['W']}, γ={cfg['rl']['gamma']:g}; {PASSES} passes, ε {EPS_START}→{EPS_END}, "
          f"step {LR} per deadline batch, seeds {list(SEEDS)}; online ε={EPS_ONLINE}. State: count × surprise × role × b.",
          f"Training env: {len(P['env_tr'].d_dl):,} decisions in {P['env_tr'].n_episodes:,} player-seasons. "
          f"Eval env: {len(P['env_ev'].d_dl):,} decisions in {P['env_ev'].n_episodes:,} player-seasons.", "",
          "## Model versions", ""] + [f"- `{m}` → `{mv(m)}`" for m in E["preds"]["model"].unique()] + [""]
    md += ["## E3 — base models", ""] + e3_tables(res["a_base_rate"], res["v2_short"],
                                                  ["a_base_rate", "c_pooled_lr_v1", "v2_short", "v2_long_b0"])
    md += reliability_md(P["ev_rows"], lab, [("p_v2_short", "v2_short"), ("p_v2_long", "v2_long")]) if score_rounds is None else []
    md += e4_md(res, E, cfg, label)
    return P, E, res, md


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_val(a) -> None:
    f, pf = P2.load()
    k, kt = tune_k(f, pf)
    print(f"k_long grid:\n{kt}\nchosen k_long={k:g}", flush=True)
    P = prepare(f, pf, ("train",), "2024-25", k)
    print(f"train env {len(P['env_tr'].d_dl)} decisions; val env {len(P['env_ev'].d_dl)}", flush=True)
    cfg, fx, agg = tune_rl(P)
    cfg["k_long_grid"] = kt.to_dict(orient="records")
    CONFIG.write_text(json.dumps(cfg, indent=1))
    print(json.dumps({k_: cfg[k_] for k_ in ("k_long", "fixed", "rl", "live")}), flush=True)
    P, E, res, md = run_block(f, pf, cfg, ("train",), "2024-25", "val", "validation 2024-25", a.B)
    head = [f"# Phase 2b validation (2024-25) — generated {stamp()}", "",
            "## Tuning grids (validation; selection is optimistic by construction)", "",
            "v2_long long-run shrinkage k (pseudo-90s), mean log loss over h=1..3:", "", kt.round(5).to_markdown(index=False), "",
            "Fixed α on v2_long (Δ vs v2_long b=0 ×1000):", "", fx.round(5).to_markdown(index=False), "",
            "RL on v2_long (mean over 5 seeds):", "", agg.round(5).to_markdown(index=False), "",
            f"Chosen → `reports/phase2b_config.json`: `{json.dumps({k_: cfg[k_] for k_ in ('k_long', 'fixed', 'rl', 'live')})}`", ""]
    (REPORTS / "phase2b_val.md").write_text("\n".join(head + md))
    (REPORTS / "phase2b_policy_val.json").write_text(json.dumps(policy_json(E, P)))
    visit_table(E, P).to_csv(REPORTS / "phase2b_policy_cells_val.csv", index=False)
    heatmap(E, REPORTS / "phase2b_policy_val.png", f"Greedy α per state on v2_long, trained on {'+'.join(P['fit_seasons'])} (val run)")
    print("\n".join(head + md))


def read_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"season": "2025-26", "note": "every evaluation that looked at 2025-26 outcomes (D5, D9, D12)",
            "uses": [{"n": 1, "phase": "1", "command": "run_phase1.py final-test --sigma 0.3 --confirm-final",
                      "started": "2026-11-27T12:31Z", "report": "reports/phase1_test.md"},
                     {"n": 2, "phase": "2", "command": "run_phase2.py final-test --confirm-final",
                      "started": "2026-11-27T13:21:55Z", "finished": "2026-11-27T13:22:01Z",
                      "report": "reports/phase2_test.md"}]}


def cmd_final(a) -> None:
    led = read_ledger()
    if any(u["phase"] == "2b" for u in led["uses"]):
        sys.exit("Phase 2b has already used 2025-26 (see reports/test_season_uses.json). Refusing to re-run.")
    if len(led["uses"]) >= MAX_TEST_USES:
        sys.exit(f"2025-26 has been used {len(led['uses'])} times. A further use needs a NEW decision (D-number) "
                 "and a code change to MAX_TEST_USES; a flag is not enough.")
    if a.confirm_reuse_test != REUSE_TOKEN:
        sys.exit(f"pass --confirm-reuse-test {REUSE_TOKEN}: this is the THIRD use of the 2025-26 test season (D12)")
    if not CONFIG.exists():
        sys.exit("run `val` first: the configuration must be frozen before the test season is touched")
    cfg = json.loads(CONFIG.read_text())
    use = {"n": len(led["uses"]) + 1, "phase": "2b", "command": f"run_phase2b.py final-test --confirm-reuse-test {REUSE_TOKEN}",
           "override": "D12 (user decision: reuse 2025-26 for Phase 2b)", "started": stamp(),
           "config_chosen_at": cfg["chosen_at"], "report": "reports/phase2b_test.md"}
    led["uses"].append(use)
    LEDGER.write_text(json.dumps(led, indent=1))      # logged BEFORE any test label is read
    out = REPORTS / "phase2b_test.md"
    out.write_text(f"# Phase 2b test (2025-26, used as test 3 times) — STARTED {use['started']}; incomplete if this is all\n")
    f, pf = P2.load()
    label = "2025-26 (REUSED: used as test 3 times, D12; scores may be optimistic)"
    P, E, res, md = run_block(f, pf, cfg, ("train", "val"), "2025-26", "test", label, a.B)
    use["finished"] = stamp()
    LEDGER.write_text(json.dumps(led, indent=1))
    head = [f"# Phase 2b test — 2025-26, used as test 3 times (D12) — started {use['started']}, finished {use['finished']}", "",
            "**Label: this season was already used as a test by Phase 1 and Phase 2, and the Phase 2b design was "
            "motivated by those results. Treat these numbers as optimistic.** Configuration read from "
            "`reports/phase2b_config.json`; everything refit on train+val. Nothing is tuned on these numbers.", ""]
    out.write_text("\n".join(head + md))
    (REPORTS / "phase2b_policy_test.json").write_text(json.dumps(policy_json(E, P)))
    visit_table(E, P).to_csv(REPORTS / "phase2b_policy_cells_test.csv", index=False)
    heatmap(E, REPORTS / "phase2b_policy_test.png", f"Greedy α per state on v2_long, trained on {'+'.join(P['fit_seasons'])} (test run)")
    E2 = dict(E)
    E2["fixed"] = E["fixed"]
    P2.b_trajectories(E2, P, REPORTS / "phase2b_b_traj_featured_test.png", REPORTS / "phase2b_b_traj_featured_test.csv",
                      "b over 2025-26 on v2_long, PROVISIONAL featured 20 (ranking.csv top 20; frozen list pending, D6)")
    print("\n".join(head + md))


def cmd_2627(a) -> None:
    if not CONFIG.exists():
        sys.exit("run `val` first")
    cfg = json.loads(CONFIG.read_text())
    led = json.loads(LEDGER_2627.read_text()) if LEDGER_2627.exists() else {"season": "2026-27", "checks": []}
    done = {r for c in led["checks"] for r in c["rounds"]}
    f, pf = P2.load()
    have = sorted(f.loc[(f["season"] == "2026-27") & f["appeared"], "round"].unique().tolist())
    rounds_all = [r for r in have if r <= a.through_gw]
    new = [r for r in rounds_all if r not in done]
    if not new:
        sys.exit(f"no unscored 2026-27 GWs ≤ {a.through_gw} (already scored: {sorted(done)})")
    chk = {"n": len(led["checks"]) + 1, "rounds": new, "started": stamp(), "config_chosen_at": cfg["chosen_at"],
           "report": f"reports/phase2b_2627_gw{new[0]}-{new[-1]}.md"}
    led["checks"].append(chk)
    LEDGER_2627.write_text(json.dumps(led, indent=1))
    label = f"2026-27 GW{new[0]}–{new[-1]} (UNTOUCHED: first and only evaluation of these rows)"
    P, E, res, md = run_block(f, pf, cfg, ("train", "val", "test"), "2026-27", f"2627_gw{new[0]}-{new[-1]}", label, a.B,
                              eval_rounds=rounds_all, score_rounds=new)
    chk["finished"] = stamp()
    LEDGER_2627.write_text(json.dumps(led, indent=1))
    # the live card must be exactly this configuration (seed LIVE_SEED)
    card = live_card_path(cfg)
    if card.exists():
        Qc = np.array(json.loads(card.read_text())["rl"]["Q"])
        same = np.allclose(Qc, E["runs"][LIVE_SEED]["Q"], atol=1e-9)
        md += [f"Live card `{card.name}` Q-table equals this run's seed {LIVE_SEED}: **{same}**", ""]
    head = [f"# Phase 2b untouched check — {label} — started {chk['started']}, finished {chk['finished']}", "",
            "Everything fit on 2022-23 GW16+ … 2025-26 (the live configuration). The RL agent simulates the whole "
            f"2026-27 season so far (GW {rounds_all[0]}–{rounds_all[-1]}); only GW {new[0]}–{new[-1]} are scored here, "
            "and each 2026-27 row is scored at most once (ledger `reports/phase2b_2627_ledger.json`).", ""]
    (REPORTS / f"phase2b_2627_gw{new[0]}-{new[-1]}.md").write_text("\n".join(head + md))
    print("\n".join(head + md))


# ----------------------------------------------------------------------------
# Live card (D14)
# ----------------------------------------------------------------------------

def live_version(cfg) -> str:
    return f"p2b.rl_{cfg['live']['mode']}.v2_long.{FEATURES_VERSION}.fit2526"


def live_card_path(cfg) -> Path:
    return MODELS_DIR / f"{live_version(cfg)}.json"


def cmd_live_card(a) -> None:
    cfg = json.loads(CONFIG.read_text())
    f, pf = P2.load()
    app = f[f["appeared"]]
    fitrows = app[app["split"].isin(("train", "val", "test"))]
    k = cfg["k_long"]
    M = fit_h(lambda: v2_long(k), fitrows)
    # training env exactly as in check-2627 (OOF p_base over the 4 fit seasons)
    P = prepare(f, pf, ("train", "val", "test"), "2026-27", k)
    for h in M:
        assert np.allclose(M[h].lr.coef_, P["M"]["v2_long"][h].lr.coef_)
    W, g, s = cfg["rl"]["W"], cfg["rl"]["gamma"], cfg["live"]["seed"]
    bins = rl.fit_bins(P["env_tr"], W)
    Q, curve = rl.train_q(P["env_tr"], W, bins, g, s, PASSES, EPS_START, EPS_END, LR)
    card = {"model_version": live_version(cfg), "created_at": stamp(),
            "decision": "D14 (live forecast switched to RL on v2-long; user-approved via the Phase 2b brief)",
            "base": {"name": "v2_long", "features": F.FEATURE_COLS_V2_LONG, "k_long": k,
                     "fit_seasons": "2022-23 GW16+ .. 2025-26 (train+val+test, minutes>0)",
                     "fit_rows": {str(h): int((fitrows["horizon"] == h).sum()) for h in M},
                     "horizons": {str(h): {"intercept": float(m.lr.intercept_[0]),
                                           "coef_std": [float(x) for x in m.lr.coef_[0]],
                                           "scaler_mean": [float(x) for x in m.scaler.mean_],
                                           "scaler_scale": [float(x) for x in m.scaler.scale_]} for h, m in M.items()}},
            "rl": {"mode": cfg["live"]["mode"], "seed": s, "W": W, "gamma": g, "aux": AUX, "bins": bins.to_dict(),
                   "Q": Q.tolist(), "alphas": rl.ALPHAS.tolist(), "lr": LR, "eps_online": EPS_ONLINE,
                   "online_rng_seed": 1000 + s, "train_curve": curve,
                   "train_env": {"decisions": int(len(P["env_tr"].d_dl)), "episodes": int(P["env_tr"].n_episodes)}},
            "config": cfg}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = live_card_path(cfg)
    if path.exists() and not a.overwrite:
        old = json.loads(path.read_text())
        ok = np.allclose(np.array(old["rl"]["Q"]), Q, atol=1e-9) and all(
            np.allclose(old["base"]["horizons"][h]["coef_std"], card["base"]["horizons"][h]["coef_std"], atol=1e-6)
            for h in card["base"]["horizons"])
        if not ok:
            sys.exit(f"{path.name}: refit differs from the frozen card; bump the version instead of overwriting")
        print(f"{path.name}: refit matches the frozen card")
        return
    path.write_text(json.dumps(card, indent=1))
    print(f"wrote {path.relative_to(ROOT)}: Q-table from seed {s}, W={W}, γ={g}, mode={cfg['live']['mode']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("val"); v.add_argument("--B", type=int, default=2000)
    t = sub.add_parser("final-test"); t.add_argument("--B", type=int, default=2000)
    t.add_argument("--confirm-reuse-test", default=None, help=f"must be {REUSE_TOKEN} (the decision allowing this reuse)")
    c = sub.add_parser("check-2627"); c.add_argument("--B", type=int, default=2000)
    c.add_argument("--through-gw", type=int, required=True, help="last 2026-27 GW whose outcomes are final (data_checked)")
    lc = sub.add_parser("live-card"); lc.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    {"val": cmd_val, "final-test": cmd_final, "check-2627": cmd_2627, "live-card": cmd_live_card}[a.cmd](a)


if __name__ == "__main__":
    main()
