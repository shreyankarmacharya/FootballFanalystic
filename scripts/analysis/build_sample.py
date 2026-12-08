"""Build the analysis sample, one row per match. Stops if the match count is not as expected."""
import json
import pandas as pd
import common as c


def is_start(match_id):
    events = json.loads((c.EVENTS / f"{match_id}.json").read_text())
    return any(
        e["type"]["name"] == "Starting XI" and e["team"]["id"] == c.BARCELONA
        and any(p["player"]["id"] == c.MESSI for p in e["tactics"]["lineup"])
        for e in events
    )


cols = ["match_id", "season", "home_away", "completed_dribbles", "messi_elapsed_minutes_known"]
d = pd.read_csv(c.MATCHES)[cols]
meas = pd.read_csv(c.MEASURES)[["match_id", "season", "home_away", "B_T2_total", "B_T2_dribble_led",
                                "B_T2_other", "A_T2_total"]]
opp = pd.read_csv(c.OPPONENT)[["match_id", "season", "home_away", "opponent", "ppg_excl_barca"]]
over = pd.read_csv(c.OVERRIDES)
assert over.match_id.tolist() == [c.OVERRIDE_MATCH]

d = d[d.season.isin(c.SEASONS)].copy()
d["exposure_source"] = "matches.csv"
d["minutes"] = d.messi_elapsed_minutes_known
row = d.match_id == c.OVERRIDE_MATCH
assert row.sum() == 1
d.loc[row, "minutes"] = over.override_messi_elapsed_seconds.iloc[0] / 60
d.loc[row, "exposure_source"] = "override"
d["is_start"] = [is_start(m) for m in d.match_id]
flow = {"matches_in_15_seasons": len(d), "starts": int(d.is_start.sum())}
d = d[d.is_start & (d.minutes >= c.MIN_MINUTES)]
flow["starts_60plus_minutes"] = len(d)
flow["starts_under_60_minutes"] = flow["starts"] - len(d)
print(flow)
if len(d) != c.EXPECTED_N:
    raise SystemExit(f"STOP: {len(d)} matches, expected {c.EXPECTED_N}")

d = d.merge(meas, on="match_id", how="left", validate="1:1", suffixes=("", "_m"))
d = d.merge(opp, on="match_id", how="left", validate="1:1", suffixes=("", "_o"))
for s in ("_m", "_o"):
    assert (d.season == d["season" + s]).all() and (d.home_away == d["home_away" + s]).all()
d = d.drop(columns=["season_m", "season_o", "home_away_m", "home_away_o"])
assert d.home_away.isin(["home", "away"]).all()

d["home"] = (d.home_away == "home").astype(int)
for new, raw in {"x": "completed_dribbles", "y": "B_T2_total", "y_dribble_led": "B_T2_dribble_led",
                 "y_other": "B_T2_other", "y_incl_set_pieces": "A_T2_total"}.items():
    d[new] = d[raw] / d.minutes * 90
d = d.rename(columns={"ppg_excl_barca": "opp_ppg"})
d = d.sort_values(["season", "match_id"]).reset_index(drop=True)
assert not d.isna().any().any(), d.isna().sum()
assert d.match_id.is_unique

c.OUT_DATA.mkdir(parents=True, exist_ok=True)
d.to_csv(c.SAMPLE, index=False)
(c.OUT_DATA / "sample_flow.json").write_text(json.dumps(flow, indent=2))
print(d.groupby("season").size().to_string())
