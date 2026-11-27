"""Phase 2 RL core: the belief-update environment (D7/D9) and tabular Q-learning.

Plain-language picture
----------------------
For every player the base model gives a probability ``p_base``. The agent keeps
one number per player, the offset ``b`` (logit scale), and publishes
``p = sigmoid(logit(p_base) + b)``. ``b`` starts at 0 at every season start.
After each gameweek in which the player appeared, the agent looks at the
player's recent evidence ``e`` ("how much more or less has he scored than the
base model expected, in logit units") and picks how far to move ``b`` toward it:

    b <- clip(b + alpha * (e - b), +-1.5),    alpha in {0, .05, .1, .2, .4}

alpha = 0 means "trust the base model"; alpha = 0.4 means "chase recent form".
The reward is how much the agent's forecast beat the base model on that
player's next appearance(s): Brier(p_base) - Brier(p_agent).

Timing (what makes it leakage-free)
-----------------------------------
* A *slot* is a (player, season, GW) with an h=1 target row (in a squad, has a fixture).
  Its deadline ``d`` is the GW's issue deadline.
* A *decision* happens at a slot if it is the player's first slot of the season or
  the player appeared in a fixture that kicked off after the previous decision's
  deadline and before ``d``. The schedule depends only on past minutes, never on
  actions. At other slots ``b`` carries over unchanged.
* The state and ``e`` use only appearances with kickoff < d (asserted).
* The reward of decision k comes from appearances in slots with deadline in
  [d_k, d_{k+1}): kickoff >= d_k (asserted), i.e. after the action was taken.
* Online Q-updates for transition k are applied at d_{k+1} (checked: every reward
  fixture kicked off before d_{k+1}; no exceptions in 2022-23..2025-26).

State: 3x3x3x3 = 81 cells
  evidence count (prior appearances, cross-season via ``code``) x
  surprise vs the agent's OWN forecasts over the last W apps x
  a third, action-independent slot feature (``aux_col``) x b bucket (down / near 0 / up).
  Phase 2 (D9): aux = minutes trend. Phase 2b (D13): aux = ROLE, the shrunk start rate
  (bucket 0 = mostly sub, 1 = mixed, 2 = mostly starts; tertile edges of the training env).
Surprise and b depend on past actions, so the next state depends on the action.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ALPHAS = np.array([0.0, 0.05, 0.1, 0.2, 0.4])
B_CLIP = 1.5
E_CLIP = 1.5
B_NEAR0 = 0.1          # |b| <= 0.1 is the "near 0" bucket
W_MAX = 8
N_STATES = 81
EPS = 1e-6


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def signal(y, xg):
    """Per-appearance evidence signal s = 0.5*y + 0.5*(1 - exp(-xG)); goals only where xG is NA."""
    y = np.asarray(y, float)
    xg = np.asarray(xg, float)
    return np.where(np.isnan(xg), y, 0.5 * y + 0.5 * (1.0 - np.exp(-np.nan_to_num(xg))))


# ----------------------------------------------------------------------------
# Environment construction
# ----------------------------------------------------------------------------

@dataclass
class Env:
    """Arrays for one simulation season-set. Built by ``build_env``."""
    # appearances (h=1 rows with minutes > 0), every season up to the env's last
    a_s: np.ndarray
    a_y: np.ndarray
    a_pb: np.ndarray
    a_kick: np.ndarray
    a_season: np.ndarray
    # decisions, sorted by deadline
    d_dl: np.ndarray
    d_episode: np.ndarray
    d_season: np.ndarray
    d_code: np.ndarray
    d_cnt: np.ndarray
    d_trend: np.ndarray
    d_win: np.ndarray          # [K, W_MAX] appearance indices, most recent last, -1 = none
    d_seg: np.ndarray          # [K, R] appearance indices whose forecasts this decision's b sets
    d_prev: np.ndarray
    d_next: np.ndarray
    batches: list = field(default_factory=list)   # decision indices per unique deadline
    n_episodes: int = 0
    meta: dict = field(default_factory=dict)

    def e(self, W: int, centre: "Centre | None" = None) -> np.ndarray:
        """Evidence vs the base model over the last W apps, clipped (action-independent).

        centre=None: the raw D9 evidence (E2/E4, bit-identical). With a ``Centre`` (Phase 2c,
        D15): e_c = clip(clip(e_raw) - c[role], +-E_CLIP), where c[role] is the training-env
        mean of the clipped raw evidence for that role tertile. Decisions with no prior
        appearance in the window keep e = 0 ("no evidence" stays "no evidence")."""
        idx = self.d_win[:, -W:]
        ok = idx >= 0
        j = np.where(ok, idx, 0)
        pb = self.a_pb[j]
        num = np.where(ok, self.a_s[j] - pb, 0).sum(1)
        den = np.where(ok, pb * (1 - pb), 0).sum(1)
        raw = np.clip(np.where(den > 0, num / np.maximum(den, EPS), 0.0), -E_CLIP, E_CLIP)
        if centre is None:
            return raw
        assert centre.W == W, (centre.W, W)
        shift = np.asarray(centre.c, float)[bucket(self.d_trend, centre.role_edges)]
        return np.where(den > 0, np.clip(raw - shift, -E_CLIP, E_CLIP), 0.0)

    def has_evidence(self, W: int) -> np.ndarray:
        """True where the decision has >= 1 appearance in its last-W window."""
        return (self.d_win[:, -W:] >= 0).any(1)


def build_env(apps: pd.DataFrame, slots: pd.DataFrame, episode_seasons, aux_col: str = "mins_trend") -> Env:
    """apps: one row per h=1 appearance: code, season, round, kickoff_time, deadline, y, xg, pb.
    slots: one row per h=1 target (code, season, round, deadline, prior_apps, <aux_col>), any minutes.
    Episodes = (code, season) for season in episode_seasons. ``aux_col`` is the third state
    feature (D9: mins_trend; D13: start_rate = role); it must be computed before the deadline.
    """
    apps = apps.sort_values(["kickoff_time", "code"]).reset_index(drop=True)
    seasons = sorted(set(apps["season"]) | set(slots["season"]))
    sid = {s: i for i, s in enumerate(seasons)}
    a_kick = apps["kickoff_time"].astype("int64").to_numpy() if apps["kickoff_time"].dtype.kind == "i" else \
        apps["kickoff_time"].values.astype("datetime64[ns]").astype("int64")
    a_season = apps["season"].map(sid).to_numpy()

    sl = (slots[slots["season"].isin(episode_seasons)]
          .groupby(["code", "season", "round"], as_index=False)
          .agg(deadline=("deadline", "first"), prior_apps=("prior_apps", "first"),
               aux=(aux_col, "first"))
          .sort_values(["code", "season", "deadline"]).reset_index(drop=True))
    sl_dl = sl["deadline"].values.astype("datetime64[ns]").astype("int64")
    sl["dl_ns"] = sl_dl
    sl["next_dl"] = sl.groupby(["code", "season"])["dl_ns"].shift(-1)

    # appearances per (code, season, round) -> indices
    apps["i"] = np.arange(len(apps))
    by_slot = apps.groupby(["code", "season", "round"])["i"].apply(list).to_dict()
    by_code = apps.groupby("code")["i"].apply(np.array).to_dict()

    rows = []
    for (code, season), g in sl.groupby(["code", "season"], sort=False):
        ai = by_code.get(code, np.array([], int))
        ak = a_kick[ai] if len(ai) else np.array([], np.int64)
        last_dl = None
        pending_seg = None
        for r in g.itertuples(index=False):
            d = r.dl_ns
            new_apps = True if last_dl is None else bool(((ak >= last_dl) & (ak < d)).any())
            seg_here = by_slot.get((code, season, r.round), [])
            if new_apps:
                w = ai[ak < d][-W_MAX:]
                rows.append({"code": code, "season": season, "dl": d, "cnt": r.prior_apps,
                             "trend": r.aux, "win": w, "seg": list(seg_here)})
                pending_seg = rows[-1]["seg"]
                last_dl = d
            else:
                pending_seg.extend(seg_here)
    K = len(rows)
    R = max([len(x["seg"]) for x in rows] + [1])
    d_win = -np.ones((K, W_MAX), int)
    d_seg = -np.ones((K, R), int)
    for k, x in enumerate(rows):
        if len(x["win"]):
            d_win[k, -len(x["win"]):] = x["win"]
        if x["seg"]:
            d_seg[k, :len(x["seg"])] = x["seg"]
    dec = pd.DataFrame({"code": [x["code"] for x in rows], "season": [x["season"] for x in rows],
                        "dl": [x["dl"] for x in rows]})
    dec["k"] = np.arange(K)
    dec["episode"] = dec.groupby(["code", "season"], sort=False).ngroup()
    order = np.lexsort((dec["code"].to_numpy(), dec["dl"].to_numpy()))
    # re-index everything in chronological order
    inv = np.empty(K, int)
    inv[order] = np.arange(K)
    dec = dec.iloc[order].reset_index(drop=True)
    d_win, d_seg = d_win[order], d_seg[order]
    cnt = np.array([rows[k]["cnt"] for k in order], float)
    trend = np.array([rows[k]["trend"] for k in order], float)
    ep = dec["episode"].to_numpy()
    # previous / next decision of the same episode
    d_prev = -np.ones(K, int)
    d_next = -np.ones(K, int)
    last = {}
    for k in range(K):
        e_ = ep[k]
        if e_ in last:
            d_prev[k] = last[e_]
            d_next[last[e_]] = k
        last[e_] = k
    dl = dec["dl"].to_numpy()
    _, starts = np.unique(dl, return_index=True)
    batches = np.split(np.arange(K), starts[1:])

    env = Env(a_s=signal(apps["y"], apps["xg"]), a_y=apps["y"].to_numpy(float), a_pb=apps["pb"].to_numpy(float),
              a_kick=a_kick, a_season=a_season, d_dl=dl, d_episode=ep,
              d_season=dec["season"].map(sid).to_numpy(), d_code=dec["code"].to_numpy(),
              d_cnt=cnt, d_trend=trend, d_win=d_win, d_seg=d_seg, d_prev=d_prev, d_next=d_next,
              batches=batches, n_episodes=int(ep.max()) + 1 if K else 0,
              meta={"seasons": seasons, "decisions": dec, "aux_col": aux_col})
    check_env_timing(env)
    return env


def check_env_timing(env: Env) -> None:
    """Leakage guards: state uses kickoff < deadline; rewards come from kickoff >= deadline
    and before the next decision (so online updates are applied only once outcomes exist)."""
    w = env.d_win
    ok = w >= 0
    if ok.any():
        kick = np.where(ok, env.a_kick[np.where(ok, w, 0)], np.iinfo(np.int64).min)
        assert (kick.max(1) < env.d_dl).all(), "state window uses an appearance at/after the deadline"
    s = env.d_seg
    ok = s >= 0
    if ok.any():
        kick = env.a_kick[np.where(ok, s, 0)]
        lo = np.where(ok, kick, np.iinfo(np.int64).max).min(1)
        assert (lo >= env.d_dl).all(), "reward uses a fixture that kicked off before the action"
        nxt = np.where(env.d_next >= 0, env.d_dl[np.maximum(env.d_next, 0)], np.iinfo(np.int64).max)
        hi = np.where(ok, kick, np.iinfo(np.int64).min).max(1)
        assert (hi < nxt).all(), "reward fixture kicks off after the next decision deadline"


# ----------------------------------------------------------------------------
# State discretisation
# ----------------------------------------------------------------------------

@dataclass
class Bins:
    cnt: tuple
    surprise: tuple
    trend: tuple                  # edges of the third state feature (minutes trend or role)
    aux_name: str = "minutes_trend"

    def to_dict(self):
        return {"evidence_count": list(self.cnt), "surprise": list(self.surprise),
                self.aux_name: list(self.trend), "b": [-B_NEAR0, B_NEAR0]}

    @classmethod
    def from_dict(cls, d: dict) -> "Bins":
        aux = [k for k in d if k not in ("evidence_count", "surprise", "b")]
        assert len(aux) == 1, d
        return cls(tuple(d["evidence_count"]), tuple(d["surprise"]), tuple(d[aux[0]]), aux[0])


AUX_NAMES = {"mins_trend": "minutes_trend", "start_rate": "role_start_rate"}


def fit_bins(env: Env, W: int) -> Bins:
    """Tertile edges from the training env. Surprise edges use the b = 0 reference policy
    (where surprise = e), since the agent's own distribution doesn't exist before training."""
    q = [1 / 3, 2 / 3]
    return Bins(tuple(np.quantile(env.d_cnt, q)), tuple(np.quantile(env.e(W), q)),
                tuple(np.quantile(env.d_trend, q)), AUX_NAMES.get(env.meta.get("aux_col"), "minutes_trend"))


@dataclass
class Centre:
    """Centring constants for the evidence (Phase 2c, D15; fixes M3). One constant per role
    tertile, for one window length W: c[k] = mean of the clipped raw evidence over the
    training-env decisions (out-of-fold p_base) in role bucket k that have evidence."""
    W: int
    role_edges: tuple
    c: tuple

    def to_dict(self):
        return {"W": int(self.W), "role_edges": [float(x) for x in self.role_edges],
                "c": [float(x) for x in self.c]}

    @classmethod
    def from_dict(cls, d: dict) -> "Centre":
        return cls(int(d["W"]), tuple(d["role_edges"]), tuple(d["c"]))


CENTRE_METHODS = ("mean", "fixed_point")


def _post_clip_zero(x: np.ndarray) -> float:
    """c such that mean(clip(x - c, +-E_CLIP)) = 0 (bisection; the map is monotone in c)."""
    lo, hi = -2 * E_CLIP, 2 * E_CLIP
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.clip(x - mid, -E_CLIP, E_CLIP).mean() > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_centre(env: Env, W: int, bins: Bins, method: str = "fixed_point") -> Centre:
    """c[role] from the TRAINING env only (e_raw does not depend on b or the policy).

    method 'mean': c = mean of the clipped raw evidence (the brief's formula). Because the
    centred value is clipped again, that leaves the training mean at about -0.03 for W = 3.
    method 'fixed_point' (used in Phase 2c, D15): c solves mean(clip(clip(e_raw) - c)) = 0
    in the training env, so the centred evidence has mean exactly 0 there, per role."""
    assert method in CENTRE_METHODS, method
    raw = env.e(W)
    has = env.has_evidence(W)
    rb = bucket(env.d_trend, bins.trend)
    xs = [raw[has & (rb == k)] for k in range(3)]
    c = tuple(float(x.mean()) if method == "mean" else float(_post_clip_zero(x)) for x in xs)
    return Centre(W, tuple(float(x) for x in bins.trend), c)


def evidence_stats(env: Env, W: int, centre: Centre | None = None) -> dict:
    """Mean evidence and share at each clip, over decisions that have evidence."""
    e = env.e(W, centre)
    has = env.has_evidence(W)
    x = e[has]
    return {"n": int(has.sum()), "mean": float(x.mean()), "median": float(np.median(x)),
            "clip_lo": float((x <= -E_CLIP + 1e-12).mean()), "clip_hi": float((x >= E_CLIP - 1e-12).mean())}


def bucket(x, edges):
    return np.digitize(x, edges)  # 0, 1, 2


def state_index(cnt_b, sur_b, trend_b, b_b):
    return ((cnt_b * 3 + sur_b) * 3 + trend_b) * 3 + b_b


def b_bucket(b):
    return np.where(b < -B_NEAR0, 0, np.where(b > B_NEAR0, 2, 1))


# ----------------------------------------------------------------------------
# Simulation (training, frozen, online, fixed alpha)
# ----------------------------------------------------------------------------

def _batch_update(Q, s, a, target, lr):
    """One damped step per visited cell toward the MEAN TD target of this batch
    (all decisions taken at the same deadline): Q[s,a] += lr * (mean target - Q[s,a]).

    Why not one step of size lr per sample: hundreds of players decide at the same
    deadline, so per-sample steps of 0.05 would make each Q value an average of only
    the last ~20 noisy Brier rewards (sd ~0.1 vs action effects ~0.001); that version
    failed the synthetic recovery test. One step per pass (averaging a whole pass)
    was too slow for values to propagate in 50 passes. Logged in E2 / D9."""
    if len(s) == 0:
        return
    cell = s * Q.shape[1] + a
    u, inv, n = np.unique(cell, return_inverse=True, return_counts=True)
    mean_t = np.bincount(inv, weights=target, minlength=len(u)) / n
    flat = Q.reshape(-1)
    flat[u] += lr * (mean_t - flat[u])


class _Acc:
    """Accumulates TD targets over a whole pass (training) for one synchronous step."""

    def __init__(self):
        self.s, self.a, self.t = [], [], []

    def add(self, s, a, t):
        self.s.append(s); self.a.append(a); self.t.append(t)

    def apply(self, Q, lr):
        if self.s:
            _batch_update(Q, np.concatenate(self.s), np.concatenate(self.a), np.concatenate(self.t), lr)


def q_values(Q: np.ndarray) -> np.ndarray:
    """Action values used to ACT: Q itself (Q-learning) or QA + QB (double Q, Q.shape = (2, S, A))."""
    return Q if Q.ndim == 2 else Q[0] + Q[1]


def greedy(Q: np.ndarray) -> np.ndarray:
    """Greedy action per state; ties (e.g. unvisited cells) -> the smallest alpha."""
    return q_values(Q).argmax(1)


def simulate(env: Env, W: int, bins: Bins, mode: str, Q: np.ndarray | None = None,
             alpha_fixed: float | None = None, eps: float = 0.0, lr: float = 0.05, gamma: float = 0.9,
             rng: np.random.Generator | None = None, centre: Centre | None = None) -> dict:
    """One chronological pass over every episode.

    mode: 'train' / 'online' (epsilon-greedy + Q updates), 'frozen' (greedy, no updates),
          'fixed' (alpha_fixed every decision).
    Q: shape (S, A) = Q-learning (D9), or (2, S, A) = double Q-learning (Phase 2c, D15):
       each sample updates ONE table, chosen by a seeded coin flip; the target for QA is
       r + gamma * QB[s', argmax QA[s']] (and symmetrically), which removes the upward bias
       of max over noisy estimates. Acting uses argmax(QA + QB).
    centre: None = raw D9 evidence; a ``Centre`` = recentred evidence (D15).
    Returns per-decision b (after the action), action index, reward, state.
    """
    rng = rng or np.random.default_rng(0)
    K = len(env.d_dl)
    e = env.e(W, centre)
    double = Q is not None and Q.ndim == 3
    b_ep = np.zeros(env.n_episodes)              # current b per episode (season start: 0)
    b_used = np.zeros(len(env.a_s))              # b under which each appearance was forecast
    b_out = np.zeros(K)
    act = np.zeros(K, int)
    rew = np.zeros(K)
    st = np.zeros(K, int)
    cb = bucket(env.d_cnt, bins.cnt)
    tb = bucket(env.d_trend, bins.trend)
    learn = mode in ("train", "online")
    acc = None  # one damped step per deadline batch (see _batch_update)
    win = env.d_win[:, -W:]
    for K_ in env.batches:
        ep = env.d_episode[K_]
        # --- state (only appearances with kickoff < deadline; agent's own forecasts) ---
        idx = win[K_]
        ok = idx >= 0
        j = np.where(ok, idx, 0)
        pb = env.a_pb[j]
        same = ok & (env.a_season[j] == env.d_season[K_][:, None])
        pa = sigmoid(logit(pb) + np.where(same, b_used[j], 0.0))
        num = np.where(ok, env.a_s[j] - pa, 0).sum(1)
        den = np.where(ok, pa * (1 - pa), 0).sum(1)
        sur = np.where(den > 0, num / np.maximum(den, EPS), 0.0)
        b_prev = b_ep[ep]
        s = state_index(cb[K_], bucket(sur, bins.surprise), tb[K_], b_bucket(b_prev))
        st[K_] = s
        # --- learn from the previous transition of these episodes (its reward is known now) ---
        if learn:
            pk = env.d_prev[K_]
            has = pk >= 0
            if has.any() and double:
                coin = rng.random(int(has.sum())) < 0.5        # True -> update QA, else QB
                sn = s[has]
                aA = Q[0][sn].argmax(1)
                aB = Q[1][sn].argmax(1)
                tgt = rew[pk[has]] + gamma * np.where(coin, Q[1][sn, aA], Q[0][sn, aB])
                ps, pa_ = st[pk[has]], act[pk[has]]
                _batch_update(Q[0], ps[coin], pa_[coin], tgt[coin], lr)
                _batch_update(Q[1], ps[~coin], pa_[~coin], tgt[~coin], lr)
            elif has.any():
                tgt = rew[pk[has]] + gamma * Q[s[has]].max(1)
                if acc is not None:
                    acc.add(st[pk[has]], act[pk[has]], tgt)
                else:
                    _batch_update(Q, st[pk[has]], act[pk[has]], tgt, lr)
        # --- act ---
        if mode == "fixed":
            a = np.full(len(K_), int(np.flatnonzero(np.isclose(ALPHAS, alpha_fixed))[0]))
        else:
            q = q_values(Q)[s]
            if mode == "frozen":
                a = q.argmax(1)  # ties -> smallest alpha (unvisited states: alpha = 0)
            else:
                a = (q + 1e-12 * rng.random(q.shape)).argmax(1)
                explore = rng.random(len(K_)) < eps
                a = np.where(explore, rng.integers(0, len(ALPHAS), len(K_)), a)
        act[K_] = a
        b_new = np.clip(b_prev + ALPHAS[a] * (e[K_] - b_prev), -B_CLIP, B_CLIP)
        b_ep[ep] = b_new
        b_out[K_] = b_new
        # --- reward on the appearances this b is published for (kickoff >= deadline) ---
        seg = env.d_seg[K_]
        okr = seg >= 0
        jr = np.where(okr, seg, 0)
        b_used[jr[okr]] = np.broadcast_to(b_new[:, None], seg.shape)[okr]
        pbr, yr = env.a_pb[jr], env.a_y[jr]
        par = sigmoid(logit(pbr) + b_new[:, None])
        rew[K_] = np.where(okr, (pbr - yr) ** 2 - (par - yr) ** 2, 0).sum(1)
        # terminal transitions: update with the final reward
        if learn:
            term = env.d_next[K_] < 0
            if term.any() and double:
                coin = rng.random(int(term.sum())) < 0.5
                st_, a_, r_ = s[term], a[term], rew[K_][term]
                _batch_update(Q[0], st_[coin], a_[coin], r_[coin], lr)
                _batch_update(Q[1], st_[~coin], a_[~coin], r_[~coin], lr)
            elif term.any():
                if acc is not None:
                    acc.add(s[term], a[term], rew[K_][term])
                else:
                    _batch_update(Q, s[term], a[term], rew[K_][term], lr)
    if acc is not None:
        acc.apply(Q, lr)
    return {"b": b_out, "action": act, "reward": rew, "state": st, "Q": Q}


LEARNERS = ("q", "double_q")
EVIDENCE = ("raw", "centred")


def train_q(env: Env, W: int, bins: Bins, gamma: float, seed: int, passes: int = 50,
            eps_start: float = 0.3, eps_end: float = 0.05, lr: float = 0.05,
            learner: str = "q", centre: Centre | None = None) -> tuple[np.ndarray, list]:
    """learner 'q' (D9; returns Q of shape (S, A)) or 'double_q' (D15; returns (2, S, A))."""
    assert learner in LEARNERS, learner
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, len(ALPHAS))) if learner == "q" else np.zeros((2, N_STATES, len(ALPHAS)))
    curve = []
    for p in range(passes):
        eps = eps_start + (eps_end - eps_start) * p / max(passes - 1, 1)
        r = simulate(env, W, bins, "train", Q=Q, eps=eps, lr=lr, gamma=gamma, rng=rng, centre=centre)
        curve.append(float(r["reward"].sum()))
    return Q, curve


# ----------------------------------------------------------------------------
# From decisions to published forecasts
# ----------------------------------------------------------------------------

def b_for_rows(env: Env, b: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """b in effect for forecast rows (code, season, deadline = issue deadline): the latest
    decision of the same player-season with decision deadline <= issue deadline, else 0."""
    dec = env.meta["decisions"][["code", "season", "dl"]].copy()
    dec["b"] = b
    r = rows[["code", "season", "deadline"]].copy()
    r["dl"] = r["deadline"].values.astype("datetime64[ns]").astype("int64")
    r["_i"] = np.arange(len(r))
    r = r.sort_values("dl")
    dec = dec.sort_values("dl")
    m = pd.merge_asof(r, dec, on="dl", by=["code", "season"], direction="backward")
    out = np.zeros(len(rows))
    out[m["_i"].to_numpy()] = m["b"].fillna(0.0).to_numpy()
    return out
