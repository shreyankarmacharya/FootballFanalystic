#!/usr/bin/env python3
"""Phase 2 experiment (E2): RL belief-update agent vs fixed alpha vs base model.

    .venv/bin/python scripts/run_phase2.py val                    # train -> 2024-25, tune, freeze config
    .venv/bin/python scripts/run_phase2.py final-test --confirm-final
                                                                  # ONE-TIME RL comparison on 2025-26

Both commands run the same ``experiment()``; only the splits differ:
  val:        fit = train (2022-23 GW16+, 2023-24)     -> evaluate 2024-25
  final-test: fit = train + val (adds 2024-25)         -> evaluate 2025-26, with the
              configuration frozen in reports/phase2_config.json by `val`.

Per run:
  * base model (c) per horizon, fit on the fit splits -> p_base for the evaluation season
    (and for earlier appearances in evidence windows);
  * the training environment uses OUT-OF-FOLD p_base (leave-one-season-out over the fit
    seasons), so the agent learns on residuals that look like live residuals;
  * state bin edges = tertiles of the training environment;
  * Q-learning: 50 chronological replay passes, eps 0.3 -> 0.05, step 0.05, 5 seeds;
  * comparisons through evaluate.py (gameweek-bootstrap, paired CIs, per horizon/slice):
    a_base_rate, c_b0 (b = 0), fixed alpha (alpha, W tuned on val), RL frozen, RL online.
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
import rl  # noqa: E402
from evaluate import KEY, SLICES, evaluate, labels, to_markdown  # noqa: E402
from features import FEATURES_PATH, PROC  # noqa: E402
from models import FEATURES_VERSION, BaseRate, PooledLR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONFIG = REPORTS / "phase2_config.json"
FEATURED_PROVISIONAL = ROOT / "data" / "featured" / "ranking.csv"

W_GRID = (3, 5, 8)
GAMMA_GRID = (0.8, 0.9, 0.95)
FIXED_ALPHAS = (0.05, 0.1, 0.2, 0.4)
SEEDS = (0, 1, 2, 3, 4)
PASSES = 50
LR = 0.05
EPS_START, EPS_END, EPS_ONLINE = 0.3, 0.05, 0.05
SPLIT_SEASON = {"val": "2024-25", "test": "2025-26"}


def mv(name: str) -> str:
    return f"p2.{name}.{FEATURES_VERSION}"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.read_parquet(FEATURES_PATH)
    pf = pd.read_parquet(PROC / "fpl_player_fixture.parquet", columns=["season", "fixture", "code", "expected_goals"])
    pf["code"] = pf["code"].astype("int64")
    return f, pf


def fit_c(rows: pd.DataFrame) -> dict:
    return {h: PooledLR().fit(rows[rows["horizon"] == h]) for h in sorted(rows["horizon"].unique())}


def predict_c(models: dict, rows: pd.DataFrame) -> np.ndarray:
    p = np.full(len(rows), np.nan)
    for h, m in models.items():
        sel = (rows["horizon"] == h).to_numpy()
        if sel.any():
            p[sel] = m.predict(rows[sel])
    return p


def env_tables(f: pd.DataFrame, pf: pd.DataFrame, pb: pd.Series, slot_mask: pd.Series, max_season: str):
    """apps (h=1 appearances up to max_season, with pb) and slots (h=1 targets where slot_mask)."""
    h1 = f[(f["horizon"] == 1) & (f["season"] <= max_season)]
    apps = h1[h1["appeared"]][["code", "season", "fixture", "round", "kickoff_time", "y"]].copy()
    apps["pb"] = pb.reindex(apps.index).to_numpy()
    if apps["pb"].isna().any():
        raise ValueError("missing p_base for an appearance in the evidence pool")
    apps = apps.merge(pf.rename(columns={"expected_goals": "xg"}), on=["season", "fixture", "code"], how="left")
    slots = f[(f["horizon"] == 1) & slot_mask][["code", "season", "round", "deadline", "prior_apps", "mins_trend"]]
    return apps, slots


def prepare(f, pf, fit_splits, eval_split) -> dict:
    """Base-model predictions and the two environments (training: out-of-fold p_base; eval: fit-split model)."""
    app = f[f["appeared"]]
    fitrows = app[app["split"].isin(fit_splits)]
    eval_season = SPLIT_SEASON[eval_split]
    fit_seasons = sorted(fitrows["season"].unique())
    # eval-time base model: fit on all fit rows
    M = fit_c(fitrows)
    pool = app[app["season"] <= eval_season]
    pb_eval = pd.Series(predict_c(M, pool), index=pool.index)
    # training env: leave-one-season-out p_base for every appearance up to the last fit season
    pool_tr = app[app["season"] <= fit_seasons[-1]]
    pb_tr = pd.Series(np.nan, index=pool_tr.index)
    for s in fit_seasons:
        Ms = fit_c(fitrows[fitrows["season"] != s])
        sel = pool_tr["season"] == s
        pb_tr[sel] = predict_c(Ms, pool_tr[sel])
    h1 = (f["horizon"] == 1)
    apps_tr, slots_tr = env_tables(f, pf, pb_tr[pool_tr["horizon"] == 1], f["split"].isin(fit_splits) & h1,
                                   fit_seasons[-1])
    apps_ev, slots_ev = env_tables(f, pf, pb_eval[pool["horizon"] == 1], (f["split"] == eval_split) & h1,
                                   eval_season)
    env_tr = rl.build_env(apps_tr, slots_tr, sorted(slots_tr["season"].unique()))
    env_ev = rl.build_env(apps_ev, slots_ev, [eval_season])
    ev_rows = app[app["split"] == eval_split].copy()
    ev_rows["p_c"] = predict_c(M, ev_rows)
    base = BaseRate()
    ev_rows["p_a"] = np.nan
    for h in sorted(ev_rows["horizon"].unique()):
        sel = ev_rows["horizon"] == h
        ev_rows.loc[sel, "p_a"] = base.fit(fitrows[fitrows["horizon"] == h]).predict(ev_rows[sel])
    return {"env_tr": env_tr, "env_ev": env_ev, "ev_rows": ev_rows, "fit_seasons": fit_seasons,
            "eval_season": eval_season, "n_fit": {int(h): int((fitrows["horizon"] == h).sum()) for h in M}}


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def apply_b(P: dict, b_dec: np.ndarray) -> np.ndarray:
    ev = P["ev_rows"]
    b = rl.b_for_rows(P["env_ev"], b_dec, ev)
    return rl.sigmoid(rl.logit(ev["p_c"].to_numpy()) + b), b


def mean_ll(P, p) -> float:
    ev = P["ev_rows"]
    return float(np.mean([logloss(ev.loc[ev["horizon"] == h, "y"].to_numpy(),
                                  p[(ev["horizon"] == h).to_numpy()]) for h in (1, 2, 3)]))


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------

def run_fixed(P, alpha, W, bins):
    r = rl.simulate(P["env_ev"], W, bins, "fixed", alpha_fixed=alpha)
    return r


def run_rl(P, W, gamma, seed):
    bins = rl.fit_bins(P["env_tr"], W)
    Q, curve = rl.train_q(P["env_tr"], W, bins, gamma, seed, PASSES, EPS_START, EPS_END, LR)
    fz = rl.simulate(P["env_ev"], W, bins, "frozen", Q=Q.copy())
    on = rl.simulate(P["env_ev"], W, bins, "online", Q=Q.copy(), eps=EPS_ONLINE, lr=LR, gamma=gamma,
                     rng=np.random.default_rng(1000 + seed))
    return {"Q": Q, "curve": curve, "frozen": fz, "online": on, "bins": bins}


def tune(P) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Validation grids. Returns chosen config + the two grid tables (mean log loss over h=1..3)."""
    base_ll = mean_ll(P, P["ev_rows"]["p_c"].to_numpy())
    fx = []
    for W in W_GRID:
        bins = rl.fit_bins(P["env_tr"], W)
        for a in FIXED_ALPHAS:
            p, _ = apply_b(P, run_fixed(P, a, W, bins)["b"])
            fx.append({"W": W, "alpha": a, "mean_logloss": mean_ll(P, p), "vs_c_x1000": (mean_ll(P, p) - base_ll) * 1000})
    fx = pd.DataFrame(fx)
    rows = []
    for W in W_GRID:
        for g in GAMMA_GRID:
            for s in SEEDS:
                r = run_rl(P, W, g, s)
                pf_, _ = apply_b(P, r["frozen"]["b"])
                po_, _ = apply_b(P, r["online"]["b"])
                rows.append({"W": W, "gamma": g, "seed": s, "frozen_ll": mean_ll(P, pf_), "online_ll": mean_ll(P, po_),
                             "frac_alpha0": float((r["frozen"]["action"] == 0).mean())})
                print(f"  W={W} gamma={g} seed={s}: frozen {rows[-1]['frozen_ll']:.5f} online {rows[-1]['online_ll']:.5f}",
                      flush=True)
    rg = pd.DataFrame(rows)
    agg = rg.groupby(["W", "gamma"]).agg(frozen_ll=("frozen_ll", "mean"), frozen_sd=("frozen_ll", "std"),
                                         online_ll=("online_ll", "mean"), frac_alpha0=("frac_alpha0", "mean")).reset_index()
    agg["frozen_vs_c_x1000"] = (agg["frozen_ll"] - base_ll) * 1000
    bf = fx.loc[fx["mean_logloss"].idxmin()]
    br = agg.loc[agg["frozen_ll"].idxmin()]
    cfg = {"fixed": {"alpha": float(bf["alpha"]), "W": int(bf["W"])},
           "rl": {"W": int(br["W"]), "gamma": float(br["gamma"])},
           "selection_metric": "mean validation log loss over h=1..3 (RL: mean over 5 seeds, frozen policy)",
           "chosen_at": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
           "constants": {"alphas": rl.ALPHAS.tolist(), "b_clip": rl.B_CLIP, "e_clip": rl.E_CLIP, "b_near0": rl.B_NEAR0,
                         "passes": PASSES, "lr": LR, "eps": [EPS_START, EPS_END], "eps_online": EPS_ONLINE,
                         "seeds": list(SEEDS)}}
    return cfg, fx, agg


def experiment(P, cfg) -> dict:
    """Headline run with a frozen configuration: predictions for every compared model."""
    ev = P["ev_rows"]
    preds = [ev[KEY].assign(model="a_base_rate", p=ev["p_a"].to_numpy()),
             ev[KEY].assign(model="c_b0", p=ev["p_c"].to_numpy())]
    Wf, af = cfg["fixed"]["W"], cfg["fixed"]["alpha"]
    fx = run_fixed(P, af, Wf, rl.fit_bins(P["env_tr"], Wf))
    pfx, bfx = apply_b(P, fx["b"])
    fname = f"fixed_a{af:g}_w{Wf}"
    preds.append(ev[KEY].assign(model=fname, p=pfx))
    W, g = cfg["rl"]["W"], cfg["rl"]["gamma"]
    runs = {}
    for s in SEEDS:
        r = run_rl(P, W, g, s)
        runs[s] = r
        for mode in ("frozen", "online"):
            p, _ = apply_b(P, r[mode]["b"])
            preds.append(ev[KEY].assign(model=f"rl_{mode}_s{s}", p=p))
    return {"preds": pd.concat(preds, ignore_index=True), "runs": runs, "fixed": fx, "fixed_name": fname,
            "W": W, "gamma": g}


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def seed_spread(res: pd.DataFrame, prefix: str) -> pd.DataFrame:
    r = res[res["model"].str.startswith(prefix) & (res["slice"] == "all")]
    t = r.groupby("horizon").agg(d_logloss_mean=("d_logloss", "mean"), d_logloss_sd=("d_logloss", "std"),
                                 d_logloss_min=("d_logloss", "min"), d_logloss_max=("d_logloss", "max"),
                                 d_brier_mean=("d_brier", "mean"), d_brier_min=("d_brier", "min"),
                                 d_brier_max=("d_brier", "max"))
    return (t * 1000).round(3)


def compact(res: pd.DataFrame, ref: str) -> str:
    rows = []
    for x in res.itertuples():
        if x.model == ref:
            continue
        rows.append({"model": x.model, "h": x.horizon, "slice": x.slice, "n": x.n,
                     f"ΔBrier vs {ref} ×1000": f"{x.d_brier*1000:+.3f} [{x.d_brier_lo*1000:+.3f}, {x.d_brier_hi*1000:+.3f}]",
                     f"Δlogloss vs {ref} ×1000": f"{x.d_logloss*1000:+.2f} [{x.d_logloss_lo*1000:+.2f}, {x.d_logloss_hi*1000:+.2f}]"})
    return pd.DataFrame(rows).to_markdown(index=False)


def action_table(E) -> pd.DataFrame:
    rows = {}
    for s, r in E["runs"].items():
        for mode in ("frozen", "online"):
            a = r[mode]["action"]
            rows[f"rl_{mode}_s{s}"] = np.bincount(a, minlength=len(rl.ALPHAS)) / len(a)
    t = pd.DataFrame(rows, index=[f"α={x:g}" for x in rl.ALPHAS]).T
    return t.round(3)


def policy_json(E, P) -> dict:
    out = {"alphas": rl.ALPHAS.tolist(), "W": E["W"], "gamma": E["gamma"], "fit_seasons": P["fit_seasons"],
           "state_index": "((count*3 + surprise)*3 + minutes_trend)*3 + b_bucket; each bucket 0=low,1=mid,2=high",
           "bins": E["runs"][SEEDS[0]]["bins"].to_dict(), "seeds": {}}
    for s, r in E["runs"].items():
        Q = r["Q"]
        visits = np.bincount(r["frozen"]["state"], minlength=rl.N_STATES)
        out["seeds"][str(s)] = {"Q": np.round(Q, 8).tolist(), "greedy_alpha": rl.ALPHAS[Q.argmax(1)].tolist(),
                                "eval_visits": visits.tolist(), "train_curve": r["curve"]}
    return out


def heatmap(E, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = list(E["runs"])
    G = np.stack([rl.ALPHAS[E["runs"][s]["Q"].argmax(1)] for s in seeds])   # seeds x 81
    med = np.median(G, axis=0)
    agree = (G == med).mean(0)
    visits = np.bincount(E["runs"][seeds[0]]["frozen"]["state"], minlength=rl.N_STATES)
    # rows: evidence count x surprise (9), cols: minutes trend x b bucket (9)
    M = np.zeros((9, 9)); A = np.zeros((9, 9)); V = np.zeros((9, 9))
    for i in range(rl.N_STATES):
        c, rem = divmod(i, 27); s_, rem = divmod(rem, 9); t, bb = divmod(rem, 3)
        M[c * 3 + s_, t * 3 + bb] = med[i]; A[c * 3 + s_, t * 3 + bb] = agree[i]; V[c * 3 + s_, t * 3 + bb] = visits[i]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.4)
    lab = ["low", "mid", "high"]
    ax.set_yticks(range(9), [f"count {lab[c]} · surprise {lab[s]}" for c in range(3) for s in range(3)], fontsize=8)
    ax.set_xticks(range(9), [f"trend {lab[t]}\nb {['down', '≈0', 'up'][b]}" for t in range(3) for b in range(3)], fontsize=7)
    for r_ in range(9):
        for c_ in range(9):
            ax.text(c_, r_, f"{M[r_, c_]:g}\n{int(A[r_, c_]*len(seeds))}/{len(seeds)}\nn={int(V[r_, c_])}",
                    ha="center", va="center", fontsize=6, color="black" if M[r_, c_] < 0.25 else "white")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="greedy α (median over seeds)", shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def featured_codes_provisional(n=20) -> pd.DataFrame:
    r = pd.read_csv(FEATURED_PROVISIONAL)
    sort = [c for c in ("rank",) if c in r.columns]
    if sort:
        r = r.sort_values(sort)
    return r.head(n)[["code", "web_name"]]


def b_trajectories(E, P, path_png: Path, path_csv: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fc = featured_codes_provisional()
    dec = P["env_ev"].meta["decisions"].copy()
    dec["deadline"] = pd.to_datetime(dec["dl"], utc=True)
    s0 = SEEDS[0]
    dec["b_rl_frozen_s0"] = E["runs"][s0]["frozen"]["b"]
    dec["alpha_rl_frozen_s0"] = rl.ALPHAS[E["runs"][s0]["frozen"]["action"]]
    dec["b_fixed"] = E["fixed"]["b"]
    t = dec[dec["code"].isin(fc["code"])].merge(fc, on="code")
    t[["code", "web_name", "season", "deadline", "b_rl_frozen_s0", "alpha_rl_frozen_s0", "b_fixed"]].to_csv(path_csv, index=False)
    fig, axes = plt.subplots(4, 5, figsize=(16, 11), sharex=True, sharey=True)
    for ax, (code, name) in zip(axes.ravel(), fc.itertuples(index=False)):
        g = t[t["code"] == code]
        ax.axhline(0, color="#999", lw=0.6)
        if len(g):
            ax.step(g["deadline"], g["b_rl_frozen_s0"], where="post", label="RL frozen (seed 0)", color="#1f5fa6")
            ax.step(g["deadline"], g["b_fixed"], where="post", label=E["fixed_name"], color="#d17b0f", alpha=0.8)
        ax.set_title(f"{name} ({len(g)} decisions)", fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)
    plt.close(fig)


def write_report(tag, P, E, cfg, res_a, res_c, extra_md, stamp) -> str:
    md = [f"# Phase 2 {tag} — generated {stamp}", "",
          f"Fit seasons: {', '.join(P['fit_seasons'])} (rows per h: {P['n_fit']}). Evaluate: {P['eval_season']}.",
          f"Config: fixed α={cfg['fixed']['alpha']:g}, W={cfg['fixed']['W']}; RL W={cfg['rl']['W']}, γ={cfg['rl']['gamma']:g}; "
          f"{PASSES} passes, ε {EPS_START}→{EPS_END}, step {LR}, seeds {list(SEEDS)}; online ε={EPS_ONLINE}.",
          f"Training env: {len(P['env_tr'].d_dl):,} decisions in {P['env_tr'].n_episodes:,} player-seasons. "
          f"Eval env: {len(P['env_ev'].d_dl):,} decisions in {P['env_ev'].n_episodes:,} player-seasons.", "",
          "## Model versions", ""]
    for m in E["preds"]["model"].unique():
        md.append(f"- `{m}` → `{mv(m)}`")
    md += [""] + extra_md
    md += ["## Paired vs c_b0 (b = 0): negative = the offset helps", "", compact(res_c, "c_b0"), "",
           "## Seed spread, RL frozen, Δ vs c_b0 ×1000 (all players)", "", seed_spread(res_c, "rl_frozen").to_markdown(), "",
           "## Seed spread, RL online, Δ vs c_b0 ×1000 (all players)", "", seed_spread(res_c, "rl_online").to_markdown(), "",
           "## Headline metrics (Δ paired vs a_base_rate)", ""]
    for h in sorted(res_a["horizon"].unique()):
        md += [f"### Horizon {h}", "", to_markdown(res_a[(res_a["horizon"] == h)]), ""]
    md += ["## Action distribution in the evaluation season (share of decisions)", "", action_table(E).to_markdown(), ""]
    return "\n".join(md)


def cmd_val(a) -> None:
    f, pf = load()
    P = prepare(f, pf, ("train",), "val")
    print(f"train env {len(P['env_tr'].d_dl)} decisions; val env {len(P['env_ev'].d_dl)}", flush=True)
    cfg, fx, agg = tune(P)
    CONFIG.write_text(json.dumps(cfg, indent=1))
    E = experiment(P, cfg)
    lab = labels(f)
    E["preds"].to_parquet(PROC / "preds_p2_val.parquet", index=False)
    res_a = evaluate(E["preds"], ref="a_base_rate", lab=lab, B=a.B)
    res_c = evaluate(E["preds"], ref="c_b0", lab=lab, B=a.B)
    res_c.to_csv(REPORTS / "phase2_val_metrics.csv", index=False)
    stamp = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%MZ}"
    extra = ["## Fixed-α grid on validation (mean log loss over h=1..3; Δ vs c_b0 ×1000)", "",
             fx.round(5).to_markdown(index=False), "",
             "## RL grid on validation (frozen policy, mean over 5 seeds)", "", agg.round(5).to_markdown(index=False), "",
             f"Chosen: `{json.dumps({k: cfg[k] for k in ('fixed', 'rl')})}` → frozen in `reports/phase2_config.json`.", ""]
    md = write_report("validation (2024-25)", P, E, cfg, res_a, res_c, extra, stamp)
    (REPORTS / "phase2_val.md").write_text(md)
    (REPORTS / "phase2_policy_val.json").write_text(json.dumps(policy_json(E, P)))
    heatmap(E, REPORTS / "phase2_policy_val.png", f"Greedy α per state, trained on {'+'.join(P['fit_seasons'])} (val run)")
    print(md)


def cmd_final(a) -> None:
    out = REPORTS / "phase2_test.md"
    if out.exists():
        sys.exit(f"{out} exists: the Phase 2 look at 2025-26 has already been used. Refusing to re-run.")
    if not a.confirm_final:
        sys.exit("pass --confirm-final: this spends the one-time Phase 2 look at the 2025-26 test season")
    if not CONFIG.exists():
        sys.exit("run `val` first: the configuration must be frozen before the test season is touched")
    cfg = json.loads(CONFIG.read_text())
    started = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ}"
    out.write_text(f"# Phase 2 FINAL test (2025-26) — STARTED {started}; incomplete if this line is all there is\n")
    f, pf = load()
    P = prepare(f, pf, ("train", "val"), "test")
    E = experiment(P, cfg)
    lab = labels(f)
    E["preds"].to_parquet(PROC / "preds_p2_test.parquet", index=False)
    res_a = evaluate(E["preds"], ref="a_base_rate", lab=lab, B=a.B)
    res_c = evaluate(E["preds"], ref="c_b0", lab=lab, B=a.B)
    res_c.to_csv(REPORTS / "phase2_test_metrics.csv", index=False)
    res_a.to_csv(REPORTS / "phase2_test_metrics_vs_a.csv", index=False)
    stamp = f"started {started}, finished {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ}"
    extra = [f"Configuration read from `reports/phase2_config.json` (chosen on validation at {cfg['chosen_at']}). "
             "Everything was refit on train+val. Do not tune anything against these numbers.", ""]
    md = write_report("FINAL test (2025-26), run once", P, E, cfg, res_a, res_c, extra, stamp)
    out.write_text(md)
    (REPORTS / "phase2_policy_test.json").write_text(json.dumps(policy_json(E, P)))
    heatmap(E, REPORTS / "phase2_policy_test.png", f"Greedy α per state, trained on {'+'.join(P['fit_seasons'])} (final run)")
    b_trajectories(E, P, REPORTS / "phase2_b_traj_featured_test.png", REPORTS / "phase2_b_traj_featured_test.csv",
                   "b over 2025-26 for the PROVISIONAL featured 20 (ranking.csv top 20; frozen list pending, D6)")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("val")
    v.add_argument("--B", type=int, default=2000)
    t = sub.add_parser("final-test")
    t.add_argument("--B", type=int, default=2000)
    t.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    {"val": cmd_val, "final-test": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
