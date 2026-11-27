#!/usr/bin/env python3
"""Live forecast job: issue P(score | plays) for every MID/FWD, horizons 1-3, before the next deadline.

    .venv/bin/python scripts/live_forecast.py              # full run, appends to forecasts/archive.csv
    .venv/bin/python scripts/live_forecast.py --dry-run    # everything except the append

Steps (each one refuses loudly rather than forecasting on incomplete data):
  1. Refresh the live-season raw files (vaastav archive + football-data; conditional GETs).
  2. Fetch FPL bootstrap-static + fixtures now; save them gzipped under data/raw/live_inputs/.
  3. Gap-fill: every *finished* GW (finished and data_checked) whose fixtures are not yet
     in the vaastav archive is fetched from FPL element-summary/{id} for every player,
     converted to the archive's merged_gw.csv columns (+ `code`) and written to
     data/raw/fpl_gapfill/<season>/merged_gw_gapfill.csv. audit_fpl_archive.py merges it,
     de-duplicated on (code, fixture) with the archive winning. Element-summary responses
     are cached per finished GW, requests go one at a time with a pause, generic UA.
  4. Re-run both audits (hard checks incl. goal reconciliation). REFUSE if any fails or if
     any fixture of a finished GW is still missing from the player table.
  5. Build features with the Phase 1 builder, issued at the next FPL deadline, from rows
     with kickoff < deadline only (asserted again here).
  6. Load the frozen live model (D15; before it D14): base = v2-long (long-run rates + playing
     time, feat-v2), fit on every labelled row through 2025-26; RL = the Phase 2c double-Q
     tables on centred evidence (E5; the card carries the centring constants).
     The RL agent replays the 2026-27 season so far (decisions at each past GW deadline,
     state from appearances with kickoff < deadline only) and then decides once more at the
     next deadline. Published p = sigmoid(logit(p_base) + b). APPEND to forecasts/archive.csv;
     rows are never edited. If the new predictions equal the latest ones already issued for
     this deadline (same model, same rows, same p), nothing is appended (inputs unchanged).
  7. One provenance line per run in forecasts/runs.jsonl.

Archive columns: issued_at (UTC, when this run issued), deadline (the next FPL deadline at
issue time = the deadline the forecast is "before"), gw (target gameweek), horizon (gw -
next gw + 1), code (persistent player id), element (2026-27 FPL id), fixture (FPL fixture
id), p (published), p_base (base model), b (RL offset on the logit scale), model_version.
Rows issued before the RL switch (model_version p1.*) have p = p_base and b = 0 (D11);
from the switch on (D14) model_version is p2b.* and b is the agent's offset; from D15 on it is p2c.*.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_football_data  # noqa: E402
import audit_fpl_archive  # noqa: E402
import features as F  # noqa: E402
import fetch_raw  # noqa: E402
import rl  # noqa: E402
from models import FEATURES_VERSION, PooledLR, design, v2_long  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LIVE_SEASON = "2026-27"
FPL = "https://fantasy.premierleague.com/api/"
UA = fetch_raw.UA
PAUSE_S = 0.6
RAW = ROOT / "data" / "raw"
LIVE_INPUTS = RAW / "live_inputs"
ES_CACHE = RAW / "fpl_element_summary"
GAPFILL = audit_fpl_archive.GAPFILL / LIVE_SEASON / "merged_gw_gapfill.csv"
FORECASTS = ROOT / "forecasts"
ARCHIVE = FORECASTS / "archive.csv"
RUNS = FORECASTS / "runs.jsonl"
MODELS_DIR = FORECASTS / "models"
LOGS = ROOT / "logs"

ARCHIVE_COLS = ["issued_at", "deadline", "gw", "horizon", "code", "element", "fixture",
                "p", "p_base", "b", "model_version"]
FIT_SPLITS = ("train", "val", "test")  # every labelled row: 2022-23 GW16 -> 2025-26
BASE_MODEL_VERSION = f"p1.c_pooled_lr.{FEATURES_VERSION}.fit2526"   # live until the D14 switch
# D15 (Phase 2c): centred evidence + double Q on v2-long; supersedes D14's
# "p2b.rl_frozen.v2_long.feat-v2.fit2526" (that card stays in forecasts/models/ for replay tests)
LIVE_MODEL_VERSION = "p2c.rl_frozen.v2_long.feat-v2.ev-centred.dq.fit2526"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


class Refuse(RuntimeError):
    """Raised when forecasting would use incomplete or inconsistent data."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ts(s) -> pd.Timestamp:
    return pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")


# ----------------------------------------------------------------------------
# FPL API
# ----------------------------------------------------------------------------

def fpl_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def fpl_get(sess: requests.Session, ep: str, retries: int = 4) -> bytes:
    err = None
    for k in range(retries):
        try:
            r = sess.get(FPL + ep, timeout=30)
            r.raise_for_status()
            json.loads(r.content)  # FPL serves an HTML page while it updates
            time.sleep(PAUSE_S)
            return r.content
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"FPL {ep}: {err}")


def fetch_live_state(sess, now: datetime) -> tuple[dict, list, dict]:
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    d = LIVE_INPUTS / now.strftime("%Y/%m/%d")
    d.mkdir(parents=True, exist_ok=True)
    prov = {}
    out = {}
    for ep in ("bootstrap-static/", "fixtures/"):
        raw = fpl_get(sess, ep)
        name = ep.strip("/")
        path = d / f"{stamp}_{name}.json.gz"
        with gzip.open(path, "wb", compresslevel=9) as gz:
            gz.write(raw)
        prov[name] = {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()}
        out[name] = json.loads(raw)
    return out["bootstrap-static"], out["fixtures"], prov


def finished_gws(bootstrap: dict) -> list[int]:
    return sorted(e["id"] for e in bootstrap["events"] if e["finished"] and e["data_checked"])


def next_event(bootstrap: dict, now: datetime) -> dict:
    up = [e for e in bootstrap["events"] if ts(e["deadline_time"]) > now]
    if not up:
        raise Refuse("no upcoming deadline in bootstrap-static (season over?)")
    return min(up, key=lambda e: ts(e["deadline_time"]))


# ----------------------------------------------------------------------------
# Gap-fill
# ----------------------------------------------------------------------------

def finished_fixture_ids(fixtures: list, fin: list[int]) -> set[int]:
    return {f["id"] for f in fixtures if f.get("event") in fin and f.get("finished")}


def archive_fixture_ids() -> tuple[set[int], int]:
    g = pd.read_csv(audit_fpl_archive.ARCHIVE / LIVE_SEASON / "merged_gw.csv", usecols=["fixture", "round"])
    return set(g["fixture"].astype(int)), int(g["round"].max())


def element_summary(sess, el_id: int, cache_dir: Path) -> dict:
    path = cache_dir / f"{el_id}.json.gz"
    if path.exists():
        return json.load(gzip.open(path))
    raw = fpl_get(sess, f"element-summary/{el_id}/")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as gz:
        gz.write(raw)
    return json.loads(raw)


def to_archive_rows(hist: list[dict], el: dict, team_names: dict) -> list[dict]:
    """element-summary history rows -> vaastav merged_gw.csv columns (+ code)."""
    rows = []
    for h in hist:
        r = dict(h)
        r["name"] = f"{el['first_name']} {el['second_name']}".strip()
        r["position"] = POS[el["element_type"]]
        r["team"] = team_names[el["team"]]
        r["xP"] = np.nan  # never loaded (leaky, D4); kept so columns match the archive
        r["GW"] = h["round"]
        r["code"] = el["code"]
        rows.append(r)
    return rows


def gapfill(sess, bootstrap: dict, fixtures: list, log) -> dict:
    fin = finished_gws(bootstrap)
    have, arch_max = archive_fixture_ids()
    need = finished_fixture_ids(fixtures, fin) - have
    info = {"archive_max_round": arch_max, "latest_finished_gw": max(fin) if fin else None,
            "gapfill_fixtures": len(need), "gapfill_gws": [], "gapfill_rows": 0, "es_requests": 0}
    GAPFILL.parent.mkdir(parents=True, exist_ok=True)
    if not need:
        if GAPFILL.exists():
            GAPFILL.unlink()  # archive has caught up; nothing to fill
        log(f"gap-fill: archive covers every finished GW (archive max round {arch_max})")
        return info
    gws = sorted({f["event"] for f in fixtures if f["id"] in need})
    info["gapfill_gws"] = gws
    cache_dir = ES_CACHE / f"{LIVE_SEASON}_gw{max(fin)}"
    team_names = {t["id"]: t["name"] for t in bootstrap["teams"]}
    rows = []
    els = bootstrap["elements"]
    log(f"gap-fill: {len(need)} fixtures in GW {gws} missing from archive; "
        f"fetching element-summary for {len(els)} players (cache {cache_dir.relative_to(ROOT)})")
    for i, el in enumerate(els):
        cached = (cache_dir / f"{el['id']}.json.gz").exists()
        es = element_summary(sess, el["id"], cache_dir)
        info["es_requests"] += 0 if cached else 1
        rows += to_archive_rows([h for h in es.get("history", []) if h["fixture"] in need], el, team_names)
        if (i + 1) % 100 == 0:
            log(f"  {i + 1}/{len(els)}")
    gap = pd.DataFrame(rows)
    if gap.empty:
        raise Refuse(f"gap-fill fetched no rows for fixtures {sorted(need)}")
    gap = gap.drop_duplicates(["code", "fixture"], keep="last")
    hdr = pd.read_csv(audit_fpl_archive.ARCHIVE / LIVE_SEASON / "merged_gw.csv", nrows=0).columns.tolist()
    cols = [c for c in hdr if c in gap.columns] + ["code"]
    gap[cols].to_csv(GAPFILL, index=False)
    info["gapfill_rows"] = len(gap)
    log(f"gap-fill: wrote {len(gap)} rows -> {GAPFILL.relative_to(ROOT)}")
    return info


# ----------------------------------------------------------------------------
# Audits + completeness
# ----------------------------------------------------------------------------

def run_audits(log) -> None:
    LOGS.mkdir(exist_ok=True)
    buf = io.StringIO()
    audit_fpl_archive.failures.clear()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc1 = audit_fpl_archive.main()
        rc2 = audit_football_data.main() if rc1 == 0 else 1
    (LOGS / "live_forecast_audit.log").write_text(buf.getvalue())
    if rc1 or rc2:
        raise Refuse(f"audit failed (fpl={rc1}, football-data={rc2}); see logs/live_forecast_audit.log")
    log("audits: all hard checks passed")


def check_complete(fixtures: list, bootstrap: dict, log) -> dict:
    fin = finished_gws(bootstrap)
    need = finished_fixture_ids(fixtures, fin)
    pf = pd.read_parquet(F.PROC / "fpl_player_fixture.parquet", columns=["season", "fixture"])
    have = set(pf.loc[pf["season"] == LIVE_SEASON, "fixture"])
    miss = sorted(need - have)
    if miss:
        raise Refuse(f"finished fixtures still missing from the player table: {miss}")
    tf = pd.read_parquet(F.PROC / "team_fixtures.parquet", columns=["season", "fixture"])
    fd_have = set(tf.loc[tf["season"] == LIVE_SEASON, "fixture"].dropna().astype(int))
    fd_miss = sorted(need - fd_have)
    if fd_miss:
        log(f"WARNING: football-data.co.uk lacks {len(fd_miss)} finished fixtures {fd_miss}: "
            "team-strength features are one round stale for those teams")
    log(f"completeness: all {len(need)} fixtures of finished GWs 1-{max(fin)} present")
    return {"fd_missing_fixtures": fd_miss}


# ----------------------------------------------------------------------------
# Live targets + features
# ----------------------------------------------------------------------------

def live_targets(bootstrap: dict, fixtures: list, nxt: dict, pf: pd.DataFrame, horizons=F.HORIZONS) -> pd.DataFrame:
    deadline = ts(nxt["deadline_time"])
    gws = {nxt["id"] + h - 1: h for h in horizons}
    fd = {t["id"]: audit_football_data.NAME_FIX.get(t["name"], t["name"]) for t in bootstrap["teams"]}
    dl = F.deadlines(pf)
    season_start = dl[(dl["season"] == LIVE_SEASON) & (dl["gw_idx"] == 0)]["deadline"].iloc[0]
    fx = [f for f in fixtures if f.get("event") in gws and not f.get("started")]
    rows = []
    for e in bootstrap["elements"]:
        if e["element_type"] not in (3, 4):
            continue
        for f in fx:
            if e["team"] not in (f["team_h"], f["team_a"]):
                continue
            home = e["team"] == f["team_h"]
            rows.append({
                "code": int(e["code"]), "element": int(e["id"]), "name": e["web_name"], "season": LIVE_SEASON,
                "fixture": int(f["id"]), "round": int(f["event"]), "kickoff_time": ts(f["kickoff_time"]),
                "was_home": home, "position": POS[e["element_type"]],
                "team": fd[e["team"]], "opp": fd[f["team_a"] if home else f["team_h"]],
                "minutes": np.nan, "goals_scored": np.nan, "starts": np.nan,
                "horizon": gws[f["event"]], "issue_round": nxt["id"], "deadline": deadline,
                "season_start": season_start,
            })
    t = pd.DataFrame(rows)
    t["kickoff_time"] = pd.to_datetime(t["kickoff_time"], utc=True)
    t["deadline"] = pd.to_datetime(t["deadline"], utc=True).astype(pf["kickoff_time"].dtype)
    t["kickoff_time"] = t["kickoff_time"].astype(pf["kickoff_time"].dtype)
    t["season_start"] = t["season_start"].astype(pf["kickoff_time"].dtype)
    return t


SOURCE_COLS = ["rows_kickoff", "apps_kickoff", "xg_kickoff", "team_state_kickoff", "opp_state_kickoff"]


def build_live(bootstrap, fixtures, nxt, now) -> tuple[pd.DataFrame, tuple]:
    pf, tf = F.load_inputs()
    targets = live_targets(bootstrap, fixtures, nxt, pf)
    pr = F.priors(pf, tf)
    live = F.assemble(targets.drop(columns=["element"]), F.player_states(pf), F.team_state(tf, pr), pr,
                      F.promoted_by_season(tf))
    live = live.merge(targets[["code", "fixture", "horizon", "element"]], on=["code", "fixture", "horizon"])
    # Leakage guard (the builder is tested in tests/test_leakage.py; re-assert on live rows):
    deadline = live["deadline"].iloc[0]
    for c in SOURCE_COLS:
        s = live[c].dropna()
        if (s >= deadline).any() or (s >= pd.Timestamp(now)).any():
            raise Refuse(f"leakage guard: {c} has a source row at/after the deadline")
    if (live["kickoff_time"] <= pd.Timestamp(now)).any():
        raise Refuse("a target fixture has already kicked off")
    return live, (pf, tf)


def fit_base(hist: pd.DataFrame) -> dict:
    tr = hist[hist["appeared"] & hist["split"].isin(FIT_SPLITS)]
    return {h: PooledLR().fit(tr[tr["horizon"] == h]) for h in sorted(tr["horizon"].unique())}


def model_card(models: dict, hist: pd.DataFrame) -> dict:
    tr = hist[hist["appeared"] & hist["split"].isin(FIT_SPLITS)]
    return {"model_version": BASE_MODEL_VERSION, "features": F.FEATURE_COLS,
            "fit_rows": {str(h): int((tr["horizon"] == h).sum()) for h in models},
            "fit_seasons": "2022-23 GW16+ .. 2025-26 (train+val+test, minutes>0)",
            "horizons": {str(h): {"intercept": float(m.lr.intercept_[0]),
                                  "coef_std": [float(x) for x in m.lr.coef_[0]],
                                  "scaler_mean": [float(x) for x in m.scaler.mean_],
                                  "scaler_scale": [float(x) for x in m.scaler.scale_]}
                         for h, m in models.items()}}


class CardModel:
    """Pooled LR rebuilt from its saved model card, so every machine (Mac, GitHub Actions)
    publishes the identical model: p = sigmoid(b0 + w . (design(x) - mean) / scale).
    cols/k_long: feat-v2 models (v2-long re-shrinks its long-run rates with k_long first)."""

    def __init__(self, h: dict, cols=None, k_long=None):
        self.b0 = h["intercept"]
        self.w = np.array(h["coef_std"])
        self.mu = np.array(h["scaler_mean"])
        self.sd = np.array(h["scaler_scale"])
        self.cols = cols
        self.k_long = k_long

    def predict(self, df):
        if self.k_long is not None:
            df = F.add_long(df.copy(), self.k_long)
        z = (design(df, self.cols) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(self.b0 + z @ self.w)))


def card_path() -> Path:
    return MODELS_DIR / f"{BASE_MODEL_VERSION}.json"


def load_or_fit_base(pf, tf, log, verify: bool = False) -> dict:
    """Load the frozen base model from forecasts/models/; fit and save it the first time.
    It is fit on closed seasons only, so refitting must reproduce it (checked with --verify-model)."""
    path = card_path()
    if path.exists() and not verify:
        card = json.loads(path.read_text())
        return {int(h): CardModel(v) for h, v in card["horizons"].items()}
    hist = F.build(pf, tf, seasons=F.TARGET_SEASONS[:-1])
    models = fit_base(hist)
    card = model_card(models, hist)
    if not path.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(card, indent=1))
        log(f"model: fit and saved {path.relative_to(ROOT)}")
    else:
        old = json.loads(path.read_text())
        for h, v in card["horizons"].items():
            a = np.array([v["intercept"]] + v["coef_std"])
            b = np.array([old["horizons"][h]["intercept"]] + old["horizons"][h]["coef_std"])
            if not np.allclose(a, b, atol=1e-4):
                raise Refuse(f"{BASE_MODEL_VERSION} h={h}: a refit no longer matches {path.name} "
                             "(training data changed); bump the model version instead of reusing it")
        log("model: refit matches the saved card (atol 1e-4)")
    return {int(h): CardModel(v) for h, v in json.loads(path.read_text())["horizons"].items()}


# ----------------------------------------------------------------------------
# Live RL model (D14): v2-long base + frozen Q-table from run_phase2b.py live-card
# ----------------------------------------------------------------------------

def rl_card_path(version: str | None = None) -> Path:
    return MODELS_DIR / f"{version or LIVE_MODEL_VERSION}.json"


def load_rl_card(pf, tf, log, verify: bool = False, version: str | None = None) -> tuple[dict, dict]:
    path = rl_card_path(version)
    if not path.exists():
        raise Refuse(f"{path.relative_to(ROOT)} missing: run the live-card command of run_phase2b.py (D14) / run_phase2c.py (D15)")
    card = json.loads(path.read_text())
    b = card["base"]
    base = {int(h): CardModel(v, b["features"], b["k_long"]) for h, v in b["horizons"].items()}
    if verify:  # refit v2-long on closed seasons; must reproduce the card
        hist = F.build(pf, tf, seasons=F.TARGET_SEASONS[:-1])
        tr = hist[hist["appeared"] & hist["split"].isin(FIT_SPLITS)]
        for h, v in b["horizons"].items():
            m = v2_long(b["k_long"]).fit(tr[tr["horizon"] == int(h)])
            if not np.allclose(m.lr.coef_[0], v["coef_std"], atol=1e-4):
                raise Refuse(f"{card['model_version']} h={h}: a refit no longer matches the card; bump the version")
        log("model: v2-long refit matches the saved card (atol 1e-4)")
    return card, base


def rl_offsets(card: dict, base: dict, live: pd.DataFrame, pf: pd.DataFrame, tf: pd.DataFrame, log) -> tuple[np.ndarray, dict]:
    """b for every live row: replay the agent over the live season so far, then decide at the
    next deadline. Same environment code as the backtests (rl.build_env asserts the timing:
    state from kickoff < deadline; rewards only from fixtures after the decision)."""
    c = card["rl"]
    # every target season, exactly like the backtest pool: a player's last W appearances can be
    # seasons old (e.g. a promoted team's players whose last PL games were in 2023-24)
    hist = F.build(pf, tf, seasons=F.TARGET_SEASONS)
    h1 = hist[hist["horizon"] == 1]
    ap = h1[h1["appeared"]]
    apps = ap[["code", "season", "fixture", "round", "kickoff_time", "y"]].copy()
    apps["pb"] = base[1].predict(ap)
    xg = pf[["season", "fixture", "code", "expected_goals"]].rename(columns={"expected_goals": "xg"})
    apps = apps.merge(xg, on=["season", "fixture", "code"], how="left")
    deadline = live["deadline"].iloc[0]
    if (apps["kickoff_time"] >= deadline).any():
        raise Refuse("RL evidence pool has an appearance at/after the deadline")
    cols = ["code", "season", "round", "deadline", "prior_apps", c["aux"]]
    past = h1[h1["season"] == LIVE_SEASON][cols]
    nxt = live[live["horizon"] == 1][cols]
    if len(past) and (past["deadline"].max() >= deadline or nxt["round"].isin(past["round"]).any()):
        raise Refuse("RL replay: a past slot is not before the next deadline")
    env = rl.build_env(apps, pd.concat([past, nxt], ignore_index=True), [LIVE_SEASON], aux_col=c["aux"])
    bins = rl.Bins.from_dict(c["bins"])
    # Phase 2b cards (D14): raw evidence, one Q-table. Phase 2c cards (D15) may carry centring
    # constants (evidence "centred") and two tables (learner "double_q", Q shape (2, S, A)).
    centre = rl.Centre.from_dict(c["centre"]) if c.get("evidence", "raw") == "centred" else None
    Q = np.array(c["Q"], float)
    if Q.ndim != (3 if c.get("learner", "q") == "double_q" else 2):
        raise Refuse(f"RL card: Q has shape {Q.shape} but learner is {c.get('learner', 'q')}")
    if c["mode"] == "frozen":
        r = rl.simulate(env, c["W"], bins, "frozen", Q=Q.copy(), centre=centre)
    else:
        r = rl.simulate(env, c["W"], bins, "online", Q=Q.copy(), eps=c["eps_online"], lr=c["lr"],
                        gamma=c["gamma"], rng=np.random.default_rng(c["online_rng_seed"]), centre=centre)
    b = rl.b_for_rows(env, r["b"], live)
    now_dec = env.d_dl == pd.Timestamp(deadline).value
    acts = r["action"][now_dec]
    info = {"rl_mode": c["mode"], "rl_evidence": c.get("evidence", "raw"), "rl_learner": c.get("learner", "q"),
            "rl_decisions_total": int(len(env.d_dl)), "rl_decisions_now": int(now_dec.sum()),
            "rl_alpha_share_now": {f"{a:g}": round(float(x), 4) for a, x in
                                   zip(rl.ALPHAS, np.bincount(acts, minlength=len(rl.ALPHAS)) / max(len(acts), 1))},
            "b_mean": round(float(b.mean()), 4), "b_nonzero_share": round(float((np.abs(b) > 1e-9).mean()), 4)}
    log(f"rl: replayed {info['rl_decisions_total']} decisions ({info['rl_decisions_now']} at this deadline); "
        f"mean b {info['b_mean']:+.4f}, nonzero share {info['b_nonzero_share']:.3f}")
    return b, info


# ----------------------------------------------------------------------------
# Archive
# ----------------------------------------------------------------------------

def read_archive() -> pd.DataFrame:
    if not ARCHIVE.exists():
        return pd.DataFrame(columns=ARCHIVE_COLS)
    return pd.read_csv(ARCHIVE)


def read_remote_archive(log) -> pd.DataFrame | None:
    """The archive as GitHub has it (origin/main), for the local backup job."""
    import subprocess
    try:
        subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=ROOT, check=True, timeout=120)
        r = subprocess.run(["git", "show", "origin/main:forecasts/archive.csv"], cwd=ROOT,
                           capture_output=True, check=True, timeout=60)
        return pd.read_csv(io.BytesIO(r.stdout))
    except Exception as e:  # noqa: BLE001
        log(f"backup: could not read origin/main archive ({e}); comparing with the local archive only")
        return None


def unchanged(new: pd.DataFrame, arch: pd.DataFrame, tol: float = 5e-6) -> bool:
    """True if the latest issue for this deadline + model has the same rows and the same p."""
    if arch.empty:
        return False
    same = arch[(arch["deadline"] == new["deadline"].iloc[0]) & (arch["model_version"] == new["model_version"].iloc[0])]
    if same.empty:
        return False
    last = same[same["issued_at"] == same["issued_at"].max()]
    k = ["gw", "horizon", "code", "element", "fixture"]
    a = last.sort_values(k).reset_index(drop=True)
    b = new.sort_values(k).reset_index(drop=True)
    if a.shape[0] != b.shape[0] or not (a[k].to_numpy() == b[k].to_numpy()).all():
        return False
    return bool(np.allclose(a[["p", "p_base", "b"]].to_numpy(float), b[["p", "p_base", "b"]].to_numpy(float), atol=tol))


def append_archive(new: pd.DataFrame) -> None:
    FORECASTS.mkdir(exist_ok=True)
    header = not ARCHIVE.exists()
    if not header:
        with ARCHIVE.open("rb") as f:
            f.seek(0, 2)
            if f.tell() > 0:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    raise Refuse("archive.csv does not end with a newline; refusing to append")
    with ARCHIVE.open("a", newline="") as f:
        new[ARCHIVE_COLS].to_csv(f, header=header, index=False, lineterminator="\n")


def fmt_ts(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def run(dry_run: bool = False, skip_refresh: bool = False, verify: bool = False, backup: bool = False) -> int:
    now = utcnow()
    LOGS.mkdir(exist_ok=True)
    logf = (LOGS / "live_forecast.log").open("a")

    def log(msg):
        line = f"[{utcnow():%Y-%m-%dT%H:%M:%SZ}] {msg}"
        print(line)
        logf.write(line + "\n")
        logf.flush()

    rec = {"run_at": fmt_ts(now), "dry_run": dry_run}
    try:
        if not skip_refresh:
            log("refresh: " + json.dumps(fetch_raw.fetch([LIVE_SEASON], verbose=False)))
        sess = fpl_session()
        bootstrap, fixtures, prov = fetch_live_state(sess, now)
        rec["inputs"] = prov
        nxt = next_event(bootstrap, now)
        rec["next_gw"], rec["deadline"] = nxt["id"], nxt["deadline_time"]
        log(f"next GW {nxt['id']} deadline {nxt['deadline_time']}")
        rec.update(gapfill(sess, bootstrap, fixtures, log))
        run_audits(log)
        rec.update(check_complete(fixtures, bootstrap, log))

        live, (pf, tf) = build_live(bootstrap, fixtures, nxt, now)
        card, models = load_rl_card(pf, tf, log, verify)
        parts = []
        for h, m in models.items():
            x = live[live["horizon"] == h]
            if len(x):
                parts.append(x.assign(p_base=m.predict(x)))
        out = pd.concat(parts, ignore_index=True)
        b, rl_info = rl_offsets(card, models, out, pf, tf, log)
        rec.update(rl_info)
        out["b"] = np.clip(b, -rl.B_CLIP, rl.B_CLIP)
        out["p"] = rl.sigmoid(rl.logit(out["p_base"].to_numpy()) + out["b"].to_numpy())
        new = pd.DataFrame({
            "issued_at": fmt_ts(now), "deadline": fmt_ts(out["deadline"].iloc[0]), "gw": out["round"].astype(int),
            "horizon": out["horizon"].astype(int), "code": out["code"].astype(int),
            "element": out["element"].astype(int), "fixture": out["fixture"].astype(int),
            "p": out["p"].round(6), "p_base": out["p_base"].round(6), "b": out["b"].round(6),
            "model_version": card["model_version"],
        }).sort_values(["horizon", "gw", "fixture", "code"]).reset_index(drop=True)
        rec.update({"model_version": card["model_version"], "rows": len(new),
                    "players": int(new["code"].nunique()), "gws": sorted(new["gw"].unique().tolist())})
        arch = read_archive()
        remote = read_remote_archive(log) if backup else None
        if remote is not None and unchanged(new, remote):
            rec["appended"] = False
            rec["reason"] = "GitHub Actions already issued identical forecasts for this deadline"
            log("backup: origin/main already has this forecast; nothing appended")
        elif unchanged(new, arch):
            rec["appended"] = False
            rec["reason"] = "identical to the latest forecast already issued for this deadline"
            log("archive: inputs unchanged since the last issue for this deadline; nothing appended")
        elif dry_run:
            rec["appended"] = False
            rec["reason"] = "dry run"
            log(f"dry run: would append {len(new)} rows ({rec['players']} players, GWs {rec['gws']})")
            print(new.describe().to_string())
        else:
            append_archive(new)
            rec["appended"] = True
            log(f"archive: appended {len(new)} rows ({rec['players']} players, GWs {rec['gws']}) "
                f"issued {fmt_ts(now)} before deadline {nxt['deadline_time']}")
        rc = 0
    except Refuse as e:
        rec["refused"] = str(e)
        log(f"REFUSED: {e}")
        rc = 2
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        log(f"ERROR: {rec['error']}")
        rc = 1
    # Only runs that changed the archive or failed go to the committed provenance log;
    # no-op runs are in logs/live_forecast.log only (keeps GitHub and local copies from diverging).
    if not dry_run and (rec.get("appended") or "refused" in rec or "error" in rec):
        FORECASTS.mkdir(exist_ok=True)
        with RUNS.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    logf.close()
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="do everything except append to the archive")
    ap.add_argument("--skip-refresh", action="store_true", help="don't re-download the vaastav/football-data files")
    ap.add_argument("--verify-model", action="store_true", help="refit the base model and check it matches its card")
    ap.add_argument("--backup", action="store_true",
                    help="local backup mode: skip if origin/main (GitHub Actions) already issued the same forecast")
    a = ap.parse_args()
    return run(a.dry_run, a.skip_refresh, a.verify_model, a.backup)


if __name__ == "__main__":
    sys.exit(main())
