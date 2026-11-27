#!/usr/bin/env python3
"""Featured-20 selection (DECISIONS D6).

Candidates: FPL MID/FWD with >=1 2026-27 appearance (season minutes > 0 in the
latest bootstrap-static snapshot) and status != 'u'.
Score: median daily English Wikipedia pageviews (agent=user, all-access),
2026-08-01 -> 2026-11-29 inclusive. Days the API omits count as 0 views.

Steps (each re-runnable):
    map        Wikipedia search API -> data/featured/wiki_mapping.csv (keeps hand edits)
    pageviews  fetch views for every mapped title -> data/featured/pageviews_raw_<UTCdate>.json
               and data/featured/ranking.csv; flags the top 40 for hand-checking
    freeze     on/after 2026-11-30 only, with the window complete and the top 40
               hand-checked -> data/featured/featured20.csv

Hand check: in wiki_mapping.csv, set `override_title` to fix a wrong article,
then `checked=yes` (and `checked_by`). Re-run `pageviews` after any override.

Wikimedia asks API clients for a User-Agent with contact info:
    --contact "<url or email>"   or env FOOTBALLFANALYSTIC_CONTACT   (required for network steps)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "data" / "raw" / "fpl_snapshots"
OUT = ROOT / "data" / "featured"
MAPPING = OUT / "wiki_mapping.csv"
RANKING = OUT / "ranking.csv"
FEATURED = OUT / "featured20.csv"

WINDOW_START, WINDOW_END = date(2026, 8, 1), date(2026, 11, 29)
FREEZE_FROM = date(2026, 11, 30)
N_FEATURED, N_CHECK = 20, 40
SEARCH_API = "https://en.wikipedia.org/w/api.php"
PV_API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
          "{title}/daily/{start}/{end}")
POS = {3: "MID", 4: "FWD"}


def session(contact: str | None) -> requests.Session:
    contact = contact or os.environ.get("FOOTBALLFANALYSTIC_CONTACT")
    if not contact:
        sys.exit("Wikimedia needs a User-Agent with contact info: pass --contact or set FOOTBALLFANALYSTIC_CONTACT")
    s = requests.Session()
    s.headers["User-Agent"] = f"FootballFanalysticFeaturedSelect/0.1 ({contact}) python-requests"
    return s


def latest_bootstrap() -> tuple[Path, dict]:
    files = sorted(SNAP.glob("*/*/*/*_bootstrap-static.json.gz"))
    if not files:
        sys.exit("no bootstrap-static snapshot found")
    return files[-1], json.load(gzip.open(files[-1]))


def candidates() -> tuple[pd.DataFrame, str]:
    path, b = latest_bootstrap()
    teams = {t["id"]: t["name"] for t in b["teams"]}
    rows = [{"code": e["code"], "element": e["id"], "web_name": e["web_name"],
             "full_name": f"{e['first_name']} {e['second_name']}".strip(), "team": teams[e["team"]],
             "position": POS[e["element_type"]], "status": e["status"], "season_minutes": e["minutes"]}
            for e in b["elements"]
            if e["element_type"] in POS and e["minutes"] > 0 and e["status"] != "u"]
    return pd.DataFrame(rows), path.name


def search(s: requests.Session, q: str) -> list[dict]:
    r = s.get(SEARCH_API, params={"action": "query", "list": "search", "srsearch": q, "srlimit": 3,
                                  "format": "json", "formatversion": 2}, timeout=30)
    r.raise_for_status()
    hits = r.json()["query"]["search"]
    if not hits:
        return []
    d = s.get(SEARCH_API, params={"action": "query", "prop": "description", "titles": "|".join(h["title"] for h in hits),
                                  "format": "json", "formatversion": 2}, timeout=30)
    d.raise_for_status()
    desc = {p["title"]: p.get("description", "") for p in d.json()["query"]["pages"]}
    return [{"title": h["title"], "description": desc.get(h["title"], "")} for h in hits]


def cmd_map(a) -> None:
    s = session(a.contact)
    cand, snap = candidates()
    old = pd.read_csv(MAPPING, dtype=str).set_index("code") if MAPPING.exists() else pd.DataFrame()
    rows = []
    for c in cand.itertuples(index=False):
        prev = old.loc[str(c.code)] if str(c.code) in old.index else None
        if prev is not None and isinstance(prev.get("wiki_title"), str):
            rows.append({**c._asdict(), **{k: prev.get(k, "") for k in
                         ["query", "wiki_title", "wiki_description", "alternatives", "auto_flag",
                          "override_title", "checked", "checked_by", "note"]}})
            continue
        q = f"{c.full_name} footballer"
        hits = search(s, q)
        time.sleep(0.1)
        top = hits[0] if hits else {"title": "", "description": ""}
        flag = "" if "footballer" in top["description"].lower() else "description lacks 'footballer'"
        rows.append({**c._asdict(), "query": q, "wiki_title": top["title"], "wiki_description": top["description"],
                     "alternatives": " | ".join(f"{h['title']} ({h['description']})" for h in hits[1:]),
                     "auto_flag": flag, "override_title": "", "checked": "", "checked_by": "", "note": ""})
    m = pd.DataFrame(rows)
    m["snapshot"] = snap
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(MAPPING, index=False)
    print(f"wrote {MAPPING}: {len(m)} candidates, {int((m['auto_flag'].fillna('') != '').sum())} auto-flagged")


def final_title(m: pd.DataFrame) -> pd.Series:
    o = m["override_title"].astype("string").fillna("").str.strip()
    return o.where(o != "", m["wiki_title"].fillna("").astype(str))


def cmd_pageviews(a) -> None:
    s = session(a.contact)
    m = pd.read_csv(MAPPING, dtype={"code": int})
    m["title"] = final_title(m)
    days = pd.date_range(WINDOW_START, WINDOW_END, freq="D")
    raw, med, last_day = {}, [], []
    for t in m["title"]:
        if not t:
            med.append(float("nan")); last_day.append(""); continue
        url = PV_API.format(title=quote(t.replace(" ", "_"), safe=""), start=WINDOW_START.strftime("%Y%m%d") + "00",
                            end=WINDOW_END.strftime("%Y%m%d") + "00")
        r = s.get(url, timeout=30)
        time.sleep(0.05)
        if r.status_code == 404:  # no views recorded at all in the window
            raw[t] = {"status": 404, "items": []}
        else:
            r.raise_for_status()
            raw[t] = {"status": r.status_code, "items": r.json().get("items", [])}
        v = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in raw[t]["items"]}, dtype=float)
        v = v.reindex(days, fill_value=0.0)
        med.append(float(v.median()))
        last_day.append(max((i["timestamp"][:8] for i in raw[t]["items"]), default=""))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    rawp = OUT / f"pageviews_raw_{stamp}.json"
    rawp.write_text(json.dumps({"fetched_at": stamp, "window": [str(WINDOW_START), str(WINDOW_END)],
                                "agent": "user", "access": "all-access", "articles": raw}, ensure_ascii=False))
    m["median_daily_views"] = med
    m["last_day_with_data"] = last_day
    m["raw_file"] = rawp.name
    r = m.sort_values("median_daily_views", ascending=False).reset_index(drop=True)
    r["rank"] = r.index + 1
    r["needs_check"] = r["rank"] <= N_CHECK
    r.to_csv(RANKING, index=False)
    print(f"wrote {rawp.name} and {RANKING}")
    print(r.head(N_CHECK)[["rank", "full_name", "team", "title", "wiki_description", "median_daily_views",
                           "auto_flag", "checked"]].to_markdown(index=False))


def cmd_freeze(a) -> None:
    today = datetime.now(timezone.utc).date()
    if today < FREEZE_FROM:
        sys.exit(f"too early: freeze is allowed on/after {FREEZE_FROM} (UTC today = {today})")
    r = pd.read_csv(RANKING, dtype={"code": int})
    m = pd.read_csv(MAPPING, dtype={"code": int}).set_index("code")
    top = r.head(N_CHECK)
    # mapping must not have changed since pageviews were fetched
    cur = final_title(m.reset_index()).set_axis(m.index)
    if (cur.reindex(top["code"]).to_numpy() != top["title"].to_numpy()).any():
        sys.exit("wiki_mapping.csv changed after the last `pageviews` run: re-run pageviews first")
    unchecked = top[m.reindex(top["code"])["checked"].fillna("").str.lower().ne("yes").to_numpy()]
    if len(unchecked):
        sys.exit(f"{len(unchecked)} of the top {N_CHECK} are not hand-checked (checked=yes): "
                 + ", ".join(unchecked["full_name"]))
    end = WINDOW_END.strftime("%Y%m%d")
    incomplete = top.head(N_FEATURED)[top.head(N_FEATURED)["last_day_with_data"].astype(str).str[:8] < end]
    if len(incomplete):
        sys.exit("window looks incomplete (no data for the last day) for: " + ", ".join(incomplete["full_name"]))
    f = r.head(N_FEATURED)[["rank", "code", "element", "full_name", "web_name", "team", "position", "title",
                            "median_daily_views", "raw_file"]].copy()
    f["frozen_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    f["window"] = f"{WINDOW_START}..{WINDOW_END}"
    f.to_csv(FEATURED, index=False)
    print(f"froze {FEATURED}")
    print(f.to_markdown(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["map", "pageviews", "freeze"])
    ap.add_argument("--contact", help="contact for the Wikimedia User-Agent (URL or email)")
    a = ap.parse_args()
    {"map": cmd_map, "pageviews": cmd_pageviews, "freeze": cmd_freeze}[a.step](a)


if __name__ == "__main__":
    main()
