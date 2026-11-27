"""Sanity checks for scripts/evaluate.py on synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate import evaluate, reliability  # noqa: E402


def _synthetic(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.uniform(0.02, 0.5, n)
    lab = pd.DataFrame({"code": np.arange(n), "season": "2024-25", "fixture": np.arange(n), "horizon": 1,
                        "round": rng.integers(1, 39, n), "y": (rng.uniform(size=n) < true_p).astype(int),
                        "newcomer": rng.integers(0, 2, n), "started": rng.integers(0, 2, n).astype(float),
                        "featured": False})
    k = lab[["code", "season", "fixture", "horizon"]]
    preds = pd.concat([k.assign(model="truth", p=true_p),
                       k.assign(model="const", p=lab["y"].mean()),
                       k.assign(model="const_copy", p=lab["y"].mean())])
    return preds, lab


def test_truth_beats_constant_and_paired_zero():
    preds, lab = _synthetic()
    r = evaluate(preds, ref="const", lab=lab, B=500).set_index(["model", "slice"])
    t, c, cc = r.loc[("truth", "all")], r.loc[("const", "all")], r.loc[("const_copy", "all")]
    assert t["brier"] < c["brier"] and t["d_brier_hi"] < 0 and t["d_logloss_hi"] < 0
    assert cc["d_brier"] == 0 and cc["d_brier_lo"] == 0 and cc["d_brier_hi"] == 0
    for m in ("brier", "logloss"):
        assert t[f"{m}_lo"] <= t[m] <= t[f"{m}_hi"]
    assert "featured20" not in r.index.get_level_values("slice")  # empty slice skipped


def test_rejects_mismatched_coverage_and_bad_p():
    preds, lab = _synthetic(500)
    with pytest.raises(ValueError):
        evaluate(preds.iloc[:-1], lab=lab, ref="const", B=50)
    bad = preds.copy()
    bad.loc[bad.index[0], "p"] = 1.5
    with pytest.raises(ValueError):
        evaluate(bad, lab=lab, ref="const", B=50)


def test_reliability_calibrated_truth():
    preds, lab = _synthetic(20000)
    t = preds[preds["model"] == "truth"].merge(lab, on=["code", "season", "fixture", "horizon"])
    rel = reliability(t["y"], t["p"])
    ok = rel[rel["n"] > 200]
    assert ((ok["obs_lo"] <= ok["mean_p"] + 0.01) & (ok["mean_p"] - 0.01 <= ok["obs_hi"])).all()
