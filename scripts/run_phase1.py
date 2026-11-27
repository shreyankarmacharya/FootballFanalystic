#!/usr/bin/env python3
"""Phase 1 experiment: no pooling vs full pooling vs partial pooling (+ baselines).

    .venv/bin/python scripts/run_phase1.py val                 # train -> 2024-25 validation
    .venv/bin/python scripts/run_phase1.py final-test --sigma S --confirm-final
                                                               # ONE-TIME check on 2025-26

`val`  fits every model per horizon on train (D5), tunes the partial-pooling
       sigma on 2024-25 log loss (mean over horizons), writes
       reports/phase1_val.md and data/processed/preds_val.parquet.
`final-test` refits the chosen configuration on train+val and scores 2025-26
       once. It refuses to run if reports/phase1_test.md already exists.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import KEY, evaluate, labels, reliability, to_markdown  # noqa: E402
from features import FEATURES_PATH  # noqa: E402
from models import BaseRate, PartialPoolingLR, PooledLR, ShrunkPlayerRate, model_version  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SIGMAS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0)
NO_POOL_SIGMA = 10.0  # effectively unpenalised player effects


def load() -> pd.DataFrame:
    f = pd.read_parquet(FEATURES_PATH)
    return f[f["appeared"]].copy()


def fit_predict(models, train, target) -> pd.DataFrame:
    out = []
    for h in sorted(target["horizon"].unique()):
        tr, te = train[train["horizon"] == h], target[target["horizon"] == h]
        for make in models:
            m = make().fit(tr)
            out.append(te[KEY].assign(model=m.name, p=m.predict(te), extra=getattr(m, "m", np.nan)))
    return pd.concat(out, ignore_index=True)


def headline_models(sigma):
    return [BaseRate, ShrunkPlayerRate, PooledLR,
            lambda: PartialPoolingLR(NO_POOL_SIGMA), lambda: PartialPoolingLR(sigma)]


def vs_pooled(preds, lab, B) -> str:
    """Paired gameweek-bootstrap CIs of every model vs the fully pooled LR (all players)."""
    from evaluate import SLICES
    r = evaluate(preds, ref=PooledLR.name, lab=lab, B=B, slices={"all": SLICES["all"]})
    r = r[r["model"] != PooledLR.name]
    rows = [{"model": x.model, "h": x.horizon, "n": x.n,
             "ΔBrier vs c (×1000)": f"{x.d_brier*1000:+.2f} [{x.d_brier_lo*1000:+.2f}, {x.d_brier_hi*1000:+.2f}]",
             "Δlogloss vs c (×1000)": f"{x.d_logloss*1000:+.2f} [{x.d_logloss_lo*1000:+.2f}, {x.d_logloss_hi*1000:+.2f}]"}
            for x in r.itertuples()]
    return pd.DataFrame(rows).to_markdown(index=False)


def cmd_val(a) -> None:
    f = load()
    train, val = f[f["split"] == "train"], f[f["split"] == "val"]
    sweep_models = [PooledLR] + [lambda s=s: PartialPoolingLR(s) for s in SIGMAS + (NO_POOL_SIGMA,)]
    sweep = fit_predict(sweep_models, train, val)
    lab = labels(f)
    # sigma sweep (point estimates; CIs are on the headline table)
    sw = sweep.merge(lab, on=KEY)
    eps = 1e-6
    pp = sw["p"].clip(eps, 1 - eps)
    sw["ll"] = -(sw["y"] * np.log(pp) + (1 - sw["y"]) * np.log(1 - pp))
    sw["br"] = (sw["p"] - sw["y"]) ** 2
    tab = sw.pivot_table(index="model", columns="horizon", values="ll", aggfunc="mean")
    tab["mean"] = tab.mean(axis=1)
    br = sw.pivot_table(index="model", columns="horizon", values="br", aggfunc="mean")
    cand = tab.drop(index=[PooledLR.name, PartialPoolingLR(NO_POOL_SIGMA).name])
    best = cand["mean"].idxmin()
    sigma = float(best.split("_s")[-1])

    preds = fit_predict(headline_models(sigma), train, val)
    shrink_m = preds.groupby(["model", "horizon"])["extra"].first().dropna()
    preds = preds.drop(columns="extra")
    preds.to_parquet(ROOT / "data" / "processed" / "preds_val.parquet", index=False)
    res = evaluate(preds, ref=BaseRate.name, lab=lab, B=a.B)
    res.to_csv(REPORTS / "phase1_val_metrics.csv", index=False)

    md = [f"# Phase 1 validation (2024-25) — generated {datetime.now(timezone.utc):%Y-%m-%d %H:%MZ}",
          "", f"Train: 2022-23 GW16+ and 2023-24. Validate: 2024-25. Bootstrap B={a.B}, resampling gameweeks.",
          f"Chosen partial-pooling sigma = **{sigma:g}** (min mean val log loss over h=1..3).",
          f"Shrunk-rate pseudo-count m (fit on train): {shrink_m.to_dict()}", "",
          "## Model versions", ""]
    for name in preds["model"].unique():
        md.append(f"- `{name}` → `p1.{name}.feat-v1`")
    md += ["", "## Sigma sweep: val log loss (×1000) by horizon", "",
           (tab * 1000).round(2).to_markdown(), "",
           "## Sigma sweep: val Brier (×1000) by horizon", "", (br * 1000).round(3).to_markdown(), "",
           "## Headline metrics (95% CI; Δ is paired vs a_base_rate, negative = better)", ""]
    for h in sorted(res["horizon"].unique()):
        md += [f"### Horizon {h}", "", to_markdown(res[res["horizon"] == h]), ""]
    md += ["## Pooling comparison: paired vs c_pooled_lr (all players; negative = better than full pooling)", "",
           vs_pooled(preds, lab, a.B), ""]
    md += ["## Reliability (h=1, all players)", ""]
    d1 = preds[preds["horizon"] == 1].merge(lab, on=KEY)
    for name, g in d1.groupby("model"):
        md += [f"### {name}", "", reliability(g["y"], g["p"]).round(4).to_markdown(index=False), ""]
    if a.player_effects:
        tr1 = train[train["horizon"] == 1]
        eff = PartialPoolingLR(sigma).fit(tr1).player_effects()
        names = tr1.drop_duplicates("code").set_index("code")["name"]
        top = pd.DataFrame({"name": names.reindex(eff.index), "b": eff,
                            "apps": tr1.groupby("code").size().reindex(eff.index)}).sort_values("b")
        md += ["## Player effects at chosen sigma (h=1): 8 lowest / 8 highest", "",
               pd.concat([top.head(8), top.tail(8)]).round(3).to_markdown(), ""]
    (REPORTS / "phase1_val.md").write_text("\n".join(md))
    print("\n".join(md))


def cmd_final(a) -> None:
    out = REPORTS / "phase1_test.md"
    if out.exists():
        sys.exit(f"{out} exists: the 2025-26 test season has already been used. Refusing to re-run.")
    if not a.confirm_final:
        sys.exit("pass --confirm-final: this spends the one-time look at the 2025-26 test season")
    f = load()
    trainval = f[f["split"].isin(["train", "val"])]
    test = f[f["split"] == "test"]
    preds = fit_predict(headline_models(a.sigma), trainval, test).drop(columns="extra")
    preds.to_parquet(ROOT / "data" / "processed" / "preds_test.parquet", index=False)
    lab = labels(f)
    res = evaluate(preds, ref=BaseRate.name, lab=lab, B=a.B)
    res.to_csv(REPORTS / "phase1_test_metrics.csv", index=False)
    stamp = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%MZ}"
    md = [f"# Phase 1 FINAL test check (2025-26) — run once at {stamp}", "",
          f"Refit on train+val (2022-23 GW16+ → 2024-25) with sigma={a.sigma:g} chosen on validation. "
          "Do not tune anything against these numbers.", ""]
    for h in sorted(res["horizon"].unique()):
        md += [f"### Horizon {h}", "", to_markdown(res[res["horizon"] == h]), ""]
    md += ["## Pooling comparison: paired vs c_pooled_lr (all players)", "", vs_pooled(preds, lab, a.B), ""]
    d1 = preds[preds["horizon"] == 1].merge(lab, on=KEY)
    md += ["## Reliability (h=1, all players)", ""]
    for name, g in d1.groupby("model"):
        md += [f"### {name}", "", reliability(g["y"], g["p"]).round(4).to_markdown(index=False), ""]
    out.write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("val")
    v.add_argument("--B", type=int, default=2000)
    v.add_argument("--player-effects", action="store_true", default=True)
    t = sub.add_parser("final-test")
    t.add_argument("--sigma", type=float, required=True)
    t.add_argument("--B", type=int, default=2000)
    t.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    {"val": cmd_val, "final-test": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
