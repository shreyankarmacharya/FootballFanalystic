"""Build opponent strength (points per game excluding matches v Barcelona).

Inputs:
  data/external/football-data/<code>/SP1.csv   Football-Data.co.uk results
  data/external/wikipedia/<YYYY–YY>_La_Liga.json  Wikipedia parse-API pages
  data/processed/matches.csv  (fixture details and scores)
Outputs:
  data/opponent-strength/team_season_strength.csv
  data/opponent-strength/match_opponent_strength.csv
  data/opponent-strength/team_name_map.csv
  data/opponent-strength/check_results.json  (cross-checks against Wikipedia and the match scores)

Run: .venv/bin/python -I scripts/opponent-strength/build_opponent_strength.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiki_tables import league_table, deduction_notes  # noqa: E402

FD_DIR = ROOT / "data/external/football-data"
WIKI_DIR = ROOT / "data/external/wikipedia"
OUT = ROOT / "data/opponent-strength"
CODES = ["0607", "0708", "0809", "0910", "1011", "1112", "1213", "1314",
         "1415", "1516", "1617", "1718", "1819", "1920", "2021"]
SB_COLS = ["match_id", "season", "match_date", "opponent_id", "opponent",
                   "home_away", "home_score", "away_score"]


def sb_season(code):   # "0607" -> "2006/2007"
    return f"20{code[:2]}/20{code[2:]}"


def wiki_season(code):  # "0607" -> "2006–07"
    return f"20{code[:2]}–{code[2:]}"


# Explicit team-name mapping. Football-Data name -> (StatsBomb name, Wikipedia
# names). Wikipedia spells some clubs differently on different season pages,
# so every spelling seen is listed; the first is the most common one.
NAME_MAP = {
    "Alaves": ("Deportivo Alavés", ["Alavés"]),
    "Almeria": ("Almería", ["Almería"]),
    "Ath Bilbao": ("Athletic Club", ["Athletic Bilbao"]),
    "Ath Madrid": ("Atlético Madrid", ["Atlético Madrid"]),
    "Barcelona": (None, ["Barcelona"]),
    "Betis": ("Real Betis", ["Real Betis"]),
    "Cadiz": ("Cádiz", ["Cádiz"]),
    "Celta": ("Celta Vigo", ["Celta Vigo", "Celta"]),
    "Cordoba": ("Córdoba CF", ["Córdoba"]),
    "Eibar": ("Eibar", ["Eibar"]),
    "Elche": ("Elche", ["Elche"]),
    "Espanol": ("Espanyol", ["Espanyol"]),
    "Getafe": ("Getafe", ["Getafe"]),
    "Gimnastic": ("Gimnàstic Tarragona", ["Gimnàstic"]),
    "Girona": ("Girona", ["Girona"]),
    "Granada": ("Granada", ["Granada"]),
    "Hercules": ("Hércules", ["Hércules"]),
    "Huesca": ("Huesca", ["Huesca"]),
    "La Coruna": ("RC Deportivo La Coruña", ["Deportivo La Coruña", "RC Deportivo"]),
    "Las Palmas": ("Las Palmas", ["Las Palmas"]),
    "Leganes": ("Leganés", ["Leganés"]),
    "Levante": ("Levante UD", ["Levante"]),
    "Malaga": ("Málaga", ["Málaga"]),
    "Mallorca": ("Mallorca", ["Mallorca"]),
    "Murcia": ("Real Murcia CF", ["Murcia"]),
    "Numancia": ("CD Numancia de Soria", ["Numancia"]),
    "Osasuna": ("Osasuna", ["Osasuna"]),
    "Real Madrid": ("Real Madrid", ["Real Madrid"]),
    "Recreativo": ("Recreativo Huelva", ["Recreativo Huelva", "Recreativo"]),
    "Santander": ("Racing Santander", ["Racing Santander", "Racing"]),
    "Sevilla": ("Sevilla", ["Sevilla"]),
    "Sociedad": ("Real Sociedad", ["Real Sociedad"]),
    "Sp Gijon": ("Sporting Gijón", ["Sporting Gijón"]),
    "Tenerife": ("Tenerife", ["Tenerife"]),
    "Valencia": ("Valencia", ["Valencia"]),
    "Valladolid": ("Real Valladolid", ["Valladolid"]),
    "Vallecano": ("Rayo Vallecano", ["Rayo Vallecano"]),
    "Villarreal": ("Villarreal", ["Villarreal"]),
    "Xerez": ("Xerez", ["Xerez"]),
    "Zaragoza": ("Real Zaragoza", ["Zaragoza"]),
}


def load_fd(code):
    path = FD_DIR / code / "SP1.csv"
    d = pd.read_csv(path, encoding="latin-1",
                    usecols=["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    d = d.dropna(how="all")
    d["season"] = sb_season(code)
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    return d


def team_table(d):
    rows = []
    for side, other, gf, ga in (("HomeTeam", "AwayTeam", "FTHG", "FTAG"),
                                ("AwayTeam", "HomeTeam", "FTAG", "FTHG")):
        x = pd.DataFrame({"team": d[side], "opp": d[other],
                          "gf": d[gf].astype(int), "ga": d[ga].astype(int)})
        rows.append(x)
    x = pd.concat(rows)
    x["pts"] = (x.gf > x.ga) * 3 + (x.gf == x.ga) * 1
    v = x.opp == "Barcelona"
    full = x.groupby("team").agg(matches=("pts", "size"), points=("pts", "sum"))
    exb = x[~v].groupby("team").agg(matches_excl_barca=("pts", "size"),
                                    points_excl_barca=("pts", "sum"))
    vb = x[v].groupby("team").size().rename("matches_vs_barca")
    t = full.join(exb).join(vb).fillna({"matches_vs_barca": 0}).reset_index()
    t["matches_vs_barca"] = t.matches_vs_barca.astype(int)
    t["ppg"] = t.points / t.matches
    t["ppg_excl_barca"] = t.points_excl_barca / t.matches_excl_barca
    # FTR consistency (scores vs. result letter)
    ftr_calc = d.apply(lambda r: "H" if r.FTHG > r.FTAG else ("A" if r.FTHG < r.FTAG else "D"), axis=1)
    return t, int((ftr_calc != d.FTR).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = {"a": {}, "b": {}, "c": {}, "wiki_pages": {}, "ftr_mismatches": {}}
    tables, fd_all = [], []
    wiki_lookup = {w: fd for fd, (_, ws) in NAME_MAP.items() for w in ws}

    for code in CODES:
        d = load_fd(code)
        fd_all.append(d)
        t, ftr_bad = team_table(d)
        s = sb_season(code)
        t.insert(0, "season", s)
        checks["ftr_mismatches"][s] = ftr_bad
        checks["a"][s] = {
            "matches": len(d), "teams": int(t.team.nunique()),
            "teams_with_38": int((t.matches == 38).sum()),
            "teams_with_2_vs_barca_(excl_barca)": int((t[t.team != "Barcelona"].matches_vs_barca == 2).sum()),
            "teams_with_36_excl_barca_(excl_barca)": int((t[t.team != "Barcelona"].matches_excl_barca == 36).sum()),
            "duplicate_fixtures": int(d.duplicated(["HomeTeam", "AwayTeam"]).sum()),
        }
        # (b) Wikipedia
        wpath = WIKI_DIR / f"{wiki_season(code)}_La_Liga.json"
        title, revid, rows = league_table(wpath)
        checks["wiki_pages"][s] = {"title": title, "revid": revid,
                                   "file": str(wpath.relative_to(ROOT)),
                                   "deduction_mentions": deduction_notes(wpath)}
        mism, unmapped, seen = [], [], set()
        fdpts = dict(zip(t.team, t.points))
        fdpld = dict(zip(t.team, t.matches))
        for pos, wname, pld, pts in rows:
            fd = wiki_lookup.get(wname)
            if fd is None:
                unmapped.append(wname)
                continue
            seen.add(fd)
            if fdpts.get(fd) != pts or fdpld.get(fd) != pld:
                mism.append({"team": fd, "wikipedia_name": wname,
                             "fd_points": fdpts.get(fd), "wiki_points": pts,
                             "fd_played": fdpld.get(fd), "wiki_played": pld})
        checks["b"][s] = {"wiki_rows": len(rows), "compared": len(seen),
                          "matched": len(seen) - len(mism), "mismatches": mism,
                          "unmapped_wiki_names": unmapped,
                          "fd_teams_missing_from_wiki": sorted(set(t.team) - seen)}
        tables.append(t)

    tss = pd.concat(tables, ignore_index=True)
    tss = tss.rename(columns={"team": "football_data_name"})
    tss = tss[["season", "football_data_name", "matches", "points", "ppg",
               "matches_vs_barca", "matches_excl_barca", "points_excl_barca",
               "ppg_excl_barca"]].sort_values(["season", "football_data_name"])
    tss.to_csv(OUT / "team_season_strength.csv", index=False)

    # --- StatsBomb matches ---
    sb = pd.read_csv(ROOT / "data/processed/matches.csv", usecols=SB_COLS)
    seasons = [sb_season(c) for c in CODES]
    sb = sb[sb.season.isin(seasons)].copy()
    sb2fd = {v[0]: k for k, v in NAME_MAP.items() if v[0]}

    # name map table, ids taken from matches.csv
    ids = sb.groupby("opponent").opponent_id.unique()
    fd_names_used = set(tss.football_data_name)
    nm = []
    for fd, (sbn, ws) in NAME_MAP.items():
        if fd not in fd_names_used:
            continue
        idv = ids.get(sbn) if sbn else None
        nm.append({"football_data_name": fd, "statsbomb_opponent_name": sbn or "",
                   "statsbomb_opponent_id": int(idv[0]) if idv is not None and len(idv) == 1 else "",
                   "wikipedia_name": ws[0],
                   "wikipedia_name_variants": ";".join(ws[1:])})
    nm = pd.DataFrame(nm)
    nm.to_csv(OUT / "team_name_map.csv", index=False)
    unmapped_sb = sorted(set(sb.opponent) - set(sb2fd))
    sb_multi = {k: list(map(int, v)) for k, v in ids.items() if len(v) != 1}
    sb_ids_per_fd = nm[nm.statsbomb_opponent_name != ""].groupby("statsbomb_opponent_name").size()
    checks["map"] = {"statsbomb_opponents_in_range": int(sb.opponent.nunique()),
                     "unmapped_statsbomb": unmapped_sb, "multi_id_names": sb_multi,
                     "statsbomb_names_mapped_to_more_than_one_fd": sb_ids_per_fd[sb_ids_per_fd > 1].index.tolist(),
                     "fd_teams_never_faced_in_statsbomb": sorted(
                         set(nm[nm.statsbomb_opponent_name != ""].statsbomb_opponent_name) - set(sb.opponent))}

    # (c) Barcelona scores
    fd = pd.concat(fd_all, ignore_index=True)
    fd_b = fd[(fd.HomeTeam == "Barcelona") | (fd.AwayTeam == "Barcelona")].copy()
    fd_b["home_away"] = (fd_b.HomeTeam == "Barcelona").map({True: "home", False: "away"})
    fd_b["fd_opp"] = fd_b.HomeTeam.where(fd_b.home_away == "away", fd_b.AwayTeam)
    sb["fd_opp"] = sb.opponent.map(sb2fd)
    sb["match_date"] = pd.to_datetime(sb.match_date)
    j = sb.merge(fd_b[["season", "fd_opp", "home_away", "date", "FTHG", "FTAG"]],
                 on=["season", "fd_opp", "home_away"], how="left", indicator=True)
    nomatch_key = j[j._merge != "both"]
    # fallback by date for any not matched on key
    fb = []
    for _, r in nomatch_key.iterrows():
        cand = fd_b[fd_b.date == r.match_date]
        fb.append({"match_id": int(r.match_id), "candidates_by_date": len(cand)})
    j = j[j._merge == "both"]
    j["score_ok"] = (j.home_score == j.FTHG) & (j.away_score == j.FTAG)
    j["date_diff_days"] = (j.match_date - j.date).dt.days
    checks["c"] = {
        "statsbomb_matches": len(sb), "matched_on_key": len(j),
        "unmatched_on_key": fb,
        "score_mismatches": j[~j.score_ok][["match_id", "season", "opponent", "home_away",
                                            "home_score", "away_score", "FTHG", "FTAG"]]
        .astype(str).to_dict("records"),
        "date_differences": j[j.date_diff_days != 0][["match_id", "season", "opponent", "home_away",
                                                      "date_diff_days"]].astype(str).to_dict("records"),
        "duplicate_match_ids_after_join": int(j.match_id.duplicated().sum()),
        "by_season": j.groupby("season").score_ok.agg(["size", "sum"]).astype(int)
        .rename(columns={"size": "matches", "sum": "scores_equal"}).to_dict("index"),
    }

    # match-level output
    mos = sb.merge(tss[["season", "football_data_name", "ppg_excl_barca"]],
                   left_on=["season", "fd_opp"], right_on=["season", "football_data_name"], how="left")
    checks["match_output"] = {"rows": len(mos), "missing_ppg": int(mos.ppg_excl_barca.isna().sum())}
    mos = mos[["match_id", "season", "opponent", "opponent_id", "home_away", "ppg_excl_barca"]]
    mos.sort_values(["season", "match_id"]).to_csv(OUT / "match_opponent_strength.csv", index=False)

    with open(OUT / "check_results.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: checks[k] for k in ("map", "match_output", "ftr_mismatches")}, ensure_ascii=False, indent=1))
    for s in seasons:
        print(s, checks["a"][s], "| wiki matched", checks["b"][s]["matched"], "/", checks["b"][s]["compared"],
              "mism", checks["b"][s]["mismatches"], "unmapped", checks["b"][s]["unmapped_wiki_names"],
              "| (c)", checks["c"]["by_season"].get(s))
    print("(c) unmatched", checks["c"]["unmatched_on_key"], "score mism", checks["c"]["score_mismatches"],
          "date diffs", checks["c"]["date_differences"])


if __name__ == "__main__":
    main()
