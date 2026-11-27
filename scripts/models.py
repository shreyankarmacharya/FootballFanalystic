"""Phase 1 baseline models. Every model: ``fit(train_df) -> self``, ``predict(df) -> p``.

Inputs are rows from data/processed/features.parquet already filtered to
``appeared`` (D2) and one horizon. ``xP`` is never used (D4).

(a) BaseRate            league base rate of the training rows
(b) ShrunkPlayerRate    (scored apps + m*p0[pos]) / (apps + m), last 38 apps; m fit on train
(c) PooledLR            logistic regression on the shared features (full pooling)
(d) PartialPoolingLR    (c) + L2-penalised player one-hot effects; sigma = prior SD of a
                        player effect on the logit scale. sigma=0 -> (c), sigma large -> no pooling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import features as F
from features import FEATURE_COLS

EPS = 1e-6
FEATURES_VERSION = "feat-v1"


def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def _logloss(y, p):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class BaseRate:
    name = "a_base_rate"

    def fit(self, df):
        self.p = float(df["y"].mean())
        return self

    def predict(self, df):
        return np.full(len(df), self.p)


class ShrunkPlayerRate:
    name = "b_shrunk_rate"
    GRID = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80)

    def fit(self, df):
        self.p0 = df.groupby("position")["y"].mean().to_dict()
        self.p0_all = float(df["y"].mean())
        scores = {m: _logloss(df["y"].to_numpy(), self._p(df, m)) for m in self.GRID}
        self.m = min(scores, key=scores.get)
        return self

    def _p(self, df, m):
        p0 = df["position"].map(self.p0).fillna(self.p0_all).to_numpy()
        return (df["scored38"].to_numpy() + m * p0) / (df["apps38"].to_numpy() + m)

    def predict(self, df):
        return self._p(df, self.m)


LOG_COLS = {"xg90", "goals90", "xg90_long", "goals90_long"}   # rates enter on the log scale


def design(df: pd.DataFrame, cols=None) -> np.ndarray:
    cols = list(FEATURE_COLS if cols is None else cols)
    X = df[cols].astype(float).copy()
    for c in cols:
        if c in LOG_COLS:
            X[c] = np.log(X[c])
    return X.to_numpy()


class PooledLR:
    """Logistic regression on standardised features. Defaults = Phase 1 model (c), feat-v1.
    ``k_long`` (feat-v2 only): re-shrink the long-run rates with this many pseudo-90s first."""
    name = "c_pooled_lr"

    def __init__(self, cols=None, name=None, k_long=None, C=1.0):
        self.cols = list(FEATURE_COLS if cols is None else cols)
        self.k_long = k_long
        self.C = C
        if name:
            self.name = name

    def _X(self, df):
        if self.k_long is not None:
            df = F.add_long(df.copy(), self.k_long)
        return design(df, self.cols)

    def fit(self, df):
        X = self._X(df)
        self.scaler = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=2000).fit(self.scaler.transform(X), df["y"])
        return self

    def predict(self, df):
        return self.lr.predict_proba(self.scaler.transform(self._X(df)))[:, 1]


def v2_short():
    return PooledLR(F.FEATURE_COLS_V2_SHORT, "v2_short")


def v2_long(k_long=F.K_LONG):
    return PooledLR(F.FEATURE_COLS_V2_LONG, f"v2_long_k{k_long:g}", k_long=k_long)


class PartialPoolingLR:
    """Shared features (prior var C=1 on standardised coefs, ~unpenalised at n~11k)
    plus player one-hot columns scaled by sigma, so each player effect b = w*sigma
    has an N(0, sigma^2) prior (sklearn's L2 is 0.5*||w||^2 with C=1).
    Players not seen in training get b = 0, i.e. they fall back to the pooled model."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.name = f"d_partial_lr_s{sigma:g}"

    def _X(self, df):
        Z = sp.csr_matrix(self.scaler.transform(design(df)))
        idx = df["code"].map(self.col).to_numpy()
        ok = ~pd.isna(idx)
        rows = np.flatnonzero(ok)
        P = sp.csr_matrix((np.full(len(rows), self.sigma), (rows, idx[ok].astype(int))),
                          shape=(len(df), len(self.col)))
        return sp.hstack([Z, P]).tocsr()

    def fit(self, df):
        self.scaler = StandardScaler().fit(design(df))
        codes = np.sort(df["code"].unique())
        self.col = pd.Series(np.arange(len(codes)), index=codes)
        self.lr = LogisticRegression(C=1.0, max_iter=5000, tol=1e-6).fit(self._X(df), df["y"])
        return self

    def predict(self, df):
        return self.lr.predict_proba(self._X(df))[:, 1]

    def player_effects(self) -> pd.Series:
        w = self.lr.coef_[0][len(FEATURE_COLS):]
        return pd.Series(w * self.sigma, index=self.col.index, name="b")


def model_version(model) -> str:
    return f"p1.{model.name}.{FEATURES_VERSION}"
