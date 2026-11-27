#!/usr/bin/env python3
"""Evaluation harness: works for any model that outputs ``p``.

Input: a long table of predictions with key columns
    code, season, fixture, horizon, model, p
(``model`` optional; a single-model file is fine). Labels and slice flags are
joined from data/processed/features.parquet, so a model only has to output p.
Only rows with minutes > 0 are scored (D2).

Reports, per model x horizon x slice:
    n, base rate, mean p, Brier, log loss, ECE, each with a 95% bootstrap CI that
    resamples whole gameweeks (season, round); and the *paired* difference vs a
    reference model (same resampled gameweeks for both), so "beats the base rate"
    has its own CI.
Plus a reliability (calibration) table.

Python:
    from evaluate import evaluate, reliability, to_markdown
    res = evaluate(preds, ref="a_base_rate")
CLI:
    .venv/bin/python scripts/evaluate.py preds.parquet --ref a_base_rate [--out report.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.parquet"
FEATURED_PATH = ROOT / "data" / "featured" / "featured20.csv"
KEY = ["code", "season", "fixture", "horizon"]
EPS = 1e-6
BINS = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 1.0]


def featured_codes(path: Path = FEATURED_PATH) -> set[int]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path)["code"].astype(int))


def labels(features: pd.DataFrame | None = None, featured: set[int] | None = None) -> pd.DataFrame:
    f = pd.read_parquet(FEATURES_PATH) if features is None else features
    f = f[f["appeared"]]
    lab = f[KEY + ["round", "y", "newcomer", "started"]].copy()
    lab["featured"] = lab["code"].isin(featured_codes() if featured is None else featured)
    return lab


SLICES = {
    "all": lambda d: np.ones(len(d), bool),
    "featured20": lambda d: d["featured"].to_numpy(),
    "newcomers": lambda d: d["newcomer"].to_numpy() == 1,
    "starters": lambda d: d["started"].to_numpy() == 1,
    "subs": lambda d: d["started"].to_numpy() == 0,
}


def _terms(y, p):
    """Per-row Brier and log-loss terms."""
    p = np.clip(p, EPS, 1 - EPS)
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(y, p, bins=BINS):
    b = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    tot = 0.0
    for k in range(len(bins) - 1):
        m = b == k
        if m.any():
            tot += m.sum() * abs(p[m].mean() - y[m].mean())
    return tot / len(y)


def reliability(y, p, bins=BINS) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    rows = []
    for k in range(len(bins) - 1):
        m = b == k
        n = int(m.sum())
        obs = y[m].mean() if n else np.nan
        # Wilson 95% interval on the observed rate
        if n:
            z = 1.96
            c = (obs + z * z / (2 * n)) / (1 + z * z / n)
            h = z * np.sqrt(obs * (1 - obs) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            lo, hi = c - h, c + h
        else:
            lo = hi = np.nan
        rows.append({"bin": f"{bins[k]:.2f}–{bins[k + 1]:.2f}", "n": n,
                     "mean_p": p[m].mean() if n else np.nan, "observed": obs, "obs_lo": lo, "obs_hi": hi})
    return pd.DataFrame(rows)


def _boot_weights(n_clusters, B, rng):
    """B x C matrix: how many times each gameweek is drawn in each bootstrap resample."""
    idx = rng.integers(0, n_clusters, size=(B, n_clusters))
    W = np.zeros((B, n_clusters))
    np.add.at(W, (np.repeat(np.arange(B), n_clusters), idx.ravel()), 1)
    return W


def evaluate(preds: pd.DataFrame, ref: str | None = "a_base_rate", lab: pd.DataFrame | None = None,
             slices: dict | None = None, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Tidy metrics table. ``preds`` needs KEY + ['p'] (+ 'model').

    Models are compared on the rows that *every* model in ``preds`` covers, so
    paired differences are like-for-like (a ValueError is raised if coverage differs).
    """
    if "model" not in preds:
        preds = preds.assign(model="model")
    if preds.duplicated(KEY + ["model"]).any():
        raise ValueError("duplicate (key, model) predictions")
    wide = preds.pivot_table(index=KEY, columns="model", values="p", aggfunc="first")
    if wide.isna().any().any():
        raise ValueError(f"models cover different rows: {wide.isna().sum().to_dict()}")
    if not np.isfinite(wide.to_numpy()).all() or ((wide < 0) | (wide > 1)).any().any():
        raise ValueError("p must be finite and in [0, 1]")
    models = list(wide.columns)
    lab = labels() if lab is None else lab
    d = wide.reset_index().merge(lab, on=KEY, how="inner")
    if d.empty:
        raise ValueError("no predictions joined to appeared label rows")
    slices = SLICES if slices is None else slices
    rng = np.random.default_rng(seed)
    out = []
    for h, dh in d.groupby("horizon"):
        for sname, fn in slices.items():
            ds = dh[fn(dh)]
            if ds.empty:
                continue
            gw = ds.groupby(["season", "round"]).ngroup().to_numpy()
            C = gw.max() + 1
            N = np.bincount(gw, minlength=C).astype(float)
            W = _boot_weights(C, B, rng)          # same resamples for every model -> paired CIs
            tot = W @ N
            y = ds["y"].to_numpy(float)
            terms = {m: _terms(y, ds[m].to_numpy(float)) for m in models}
            sums = {m: [np.bincount(gw, t, minlength=C) for t in terms[m]] for m in models}
            for m in models:
                p = ds[m].to_numpy(float)
                row = {"model": m, "horizon": h, "slice": sname, "n": len(ds), "gws": C,
                       "rate": y.mean(), "mean_p": p.mean(), "ece": ece(y, p)}
                for j, met in enumerate(["brier", "logloss"]):
                    S = sums[m][j]
                    row[met] = S.sum() / N.sum()
                    row[f"{met}_lo"], row[f"{met}_hi"] = np.percentile((W @ S) / tot, [2.5, 97.5])
                    if ref in sums:
                        D = S - sums[ref][j]
                        row[f"d_{met}"] = D.sum() / N.sum()
                        row[f"d_{met}_lo"], row[f"d_{met}_hi"] = np.percentile((W @ D) / tot, [2.5, 97.5])
                out.append(row)
    return pd.DataFrame(out)


def to_markdown(res: pd.DataFrame, metric_cols=("brier", "logloss"), with_delta=True) -> str:
    def ci(r, m, scale=1.0, fmt="{:.4f}"):
        return f"{fmt.format(r[m] * scale)} [{fmt.format(r[m + '_lo'] * scale)}, {fmt.format(r[m + '_hi'] * scale)}]"
    rows = []
    for _, r in res.iterrows():
        x = {"model": r["model"], "h": r["horizon"], "slice": r["slice"], "n": r["n"],
             "rate": f"{r['rate']:.3f}", "mean_p": f"{r['mean_p']:.3f}"}
        for m in metric_cols:
            x[m] = ci(r, m)
        if with_delta and "d_brier" in r and pd.notna(r.get("d_brier")):
            x["ΔBrier vs ref (×1000)"] = ci(r, "d_brier", 1000, "{:+.2f}")
            x["Δlogloss vs ref (×1000)"] = ci(r, "d_logloss", 1000, "{:+.2f}")
        x["ECE"] = f"{r['ece']:.4f}"
        rows.append(x)
    return pd.DataFrame(rows).to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate any p-outputting model.")
    ap.add_argument("preds", type=Path, help="parquet/csv with code, season, fixture, horizon, [model,] p")
    ap.add_argument("--ref", default="a_base_rate")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    preds = pd.read_parquet(a.preds) if a.preds.suffix == ".parquet" else pd.read_csv(a.preds)
    res = evaluate(preds, ref=a.ref, B=a.B)
    md = to_markdown(res)
    if a.out:
        a.out.write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
