"""Weighted least squares and the season-stratified reshuffles.

Point estimates: plain least squares on the full design matrix (season dummies + adjustments + x).
Reshuffles: the same model, refitted from weighted sums of squares/products. Season dummies are removed by
subtracting each season's weighted mean (Frisch-Waugh-Lovell), which gives the identical coefficient on x.
verify.py checks this against full refits.
"""
import numpy as np
import common as c


def design(d, adjust=True, with_x=True):
    cols = [(d.season == s).to_numpy(float) for s in sorted(d.season.unique())]
    if adjust:
        cols += [d.home.to_numpy(float), d.opp_ppg.to_numpy(float)]
    if with_x:
        cols.append(d.x.to_numpy(float))
    return np.column_stack(cols)


def wls(X, y, w):
    r = np.sqrt(w)
    beta, _, rank, _ = np.linalg.lstsq(X * r[:, None], y * r, rcond=None)
    assert rank == X.shape[1], "design matrix is not full rank"
    return beta


def draw_indices(d):
    """Row positions drawn with replacement inside each season (seasons in order, rows by match_id)."""
    rng = np.random.default_rng(c.SEED)
    season = d.season.to_numpy()
    parts = []
    for s in sorted(d.season.unique()):
        rows = np.flatnonzero(season == s)
        parts.append(rows[rng.integers(0, len(rows), size=(c.N_BOOT, len(rows)))])
    return np.hstack(parts)


def bootstrap(d, y_cols, adjust=True):
    """b for each y column and the minutes-weighted mean of each, per reshuffle (same matches for all)."""
    n, B = len(d), c.N_BOOT
    idx = draw_indices(d)
    counts = np.bincount((idx + np.arange(B)[:, None] * n).ravel(), minlength=B * n).reshape(B, n)
    W = counts * d.minutes.to_numpy()
    codes = np.unique(d.season.to_numpy(), return_inverse=True)[1]
    S = np.eye(codes.max() + 1)[codes]
    Ws = W @ S
    reg = (["home", "opp_ppg"] if adjust else []) + ["x"]
    # Centring on fixed season means does not change b; it only improves numerical precision.
    cen = {v: (d[v] - d.groupby("season")[v].transform("mean")).to_numpy() for v in reg + y_cols}
    sums = {v: W @ (S * z[:, None]) for v, z in cen.items()}

    def cross(a, b):
        return W @ (cen[a] * cen[b]) - (sums[a] * sums[b] / Ws).sum(axis=1)

    XX = np.stack([np.stack([cross(a, b) for b in reg], -1) for a in reg], -2)
    Xy = np.stack([np.stack([cross(a, y) for y in y_cols], -1) for a in reg], -2)
    beta_x = np.linalg.solve(XX, Xy)[:, -1, :]
    means = np.stack([W @ d[y].to_numpy() / W.sum(axis=1) for y in y_cols], -1)
    return beta_x, means


def verdict(ans, lo, hi):
    if abs(ans) >= c.THRESHOLD and (lo > 0 or hi < 0):
        return "it matters"
    if lo > -c.THRESHOLD and hi < c.THRESHOLD:
        return "too small to matter"
    return "can't tell"


def summarise(b, normal, boot_answers, n):
    ans = c.PER_DRIBBLES * b / normal * 100
    lo, hi = np.percentile(boot_answers, c.PCTS)
    assert np.isfinite(boot_answers).all() and len(boot_answers) == c.N_BOOT
    return {"n_matches": int(n), "b": float(b), "normal": float(normal), "answer_pct": float(ans),
            "range_low_pct": float(lo), "range_high_pct": float(hi),
            "verdict": verdict(ans, lo, hi)}


def run(d, y="y", adjust=True):
    d = d.reset_index(drop=True)
    w = d.minutes.to_numpy()
    b = wls(design(d, adjust), d[y].to_numpy(), w)[-1]
    normal = np.average(d[y], weights=w)
    bb, bn = bootstrap(d, [y], adjust)
    return summarise(b, normal, c.PER_DRIBBLES * bb[:, 0] / bn[:, 0] * 100, len(d))
