# Data Audit — Phase 0

_Run 2026-11-27. Reproduce with:_

```bash
.venv/bin/python scripts/audit_fpl_archive.py      # FPL archive -> data/processed/fpl_player_fixture.parquet
.venv/bin/python scripts/audit_football_data.py    # football-data join -> data/processed/team_fixtures.parquet
```

Both scripts exit non-zero if a hard check fails (missing columns, broken `code` joins, duplicate keys, goals that don't reconcile with the final score, unmatched fixtures). **Both currently pass.**

## Headline findings

1. **The data supports the plan.** All 11 seasons (2016-17 → 2026-27 GW10) load. In every season, every row joins to the persistent `code`, kickoff times have no nulls, each fixture has exactly two derived teams, and every fixture's player goals plus opposition own goals match the final score (100%, after the cleaning below).
2. **2022-23 xG and `starts` are fake zeros for GW1–15.** FPL only began publishing them at GW16, after the World Cup break. Before that the archive stores **0, not null**. Naively, MID/FWD goals ÷ xG looked like 1.49, and only 42% of appearances looked like starts. The audit now masks those rounds to NA. After masking: goals/xG = 0.95 and starter share = 66%, in line with later seasons. **2022-23 gives ~4.4k usable xG rows, not ~6.8k.**
3. **Two archive defects, now cleaned automatically:**
   - 2019-20: fixture 275 was postponed from GW29 to GW39. Every player has a 0-minute placeholder row in GW29 plus the real row (59 rows dropped). The script drops a duplicate only if it is a 0-minute row. Otherwise it fails.
   - 2025-26: element 100 (Junior Kroupi) has 10 exact duplicate rows. These caused all three goal-reconciliation failures in that season.
4. **The target is well defined and stable.** MID/FWD P(goal | appeared) is about 12–13.5% in every season. Starters score at about 15–17%, substitutes at about 4–6%, roughly a 3× gap. About 65% of appearances are starts. The headline number mixes these two, so recent start rate has to be a key feature, as expected.
5. **Volume:** about 6.1k–7.0k MID/FWD appearances per season (minutes > 0). That is plenty for this RAM. The unconditional rate (all rows, including non-appearances) is only 4.7–6.7%. Over half of MID/FWD player–fixture rows are non-appearances, so excluding them matters.
6. **football-data.co.uk joins perfectly.** For 2016-17 → 2025-26 that is 3,800/3,800 matches, plus 100/100 archived 2026-27 matches, with no score mismatches and no dates more than 1 day apart. The key is (season, home, away), with a 6-entry name map. **New:** the 2026-27 file has team match xG (`HxG`, `AxG`). Earlier seasons don't.
7. **2026-27 archive lag:** vaastav currently stops at GW10. GW11 (10 matches, finished 2026-11-23) is in football-data but not yet in the archive. Live features must fill the gap from the FPL API `element-summary/{id}`, or wait for the archive.
8. **About 36% of players turn over each season.** Of each season's player codes, ~60–72% carried over from the previous season. Newcomers (promoted clubs, signings) have no FPL history, so the model needs a sensible prior for players with no history.

## Per-season coverage (FPL archive)

`usable_rows` = MID/FWD with minutes > 0. The starter/sub and xG rows use only rounds where xG/starts are real (see finding 2). Percentages are in %.

|                                 | 2016-17     | 2017-18     | 2018-19     | 2019-20     | 2020-21   | 2021-22   | 2022-23   | 2023-24   | 2024-25   | 2025-26   | 2026-27   |
|:--------------------------------|:------------|:------------|:------------|:------------|:----------|:----------|:----------|:----------|:----------|:----------|:----------|
| rows_raw                        | 23679       | 22467       | 21790       | 22560       | 24365     | 25447     | 26505     | 29725     | 27605     | 29757     | 6562      |
| has_position                    | False       | False       | False       | False       | True      | True      | True      | True      | True      | True      | True      |
| has_team                        | False       | False       | False       | False       | True      | True      | True      | True      | True      | True      | True      |
| has_starts                      | False       | False       | False       | False       | False     | False     | True      | True      | True      | True      | True      |
| has_expected_goals              | False       | False       | False       | False       | False     | False     | True      | True      | True      | True      | True      |
| has_expected_assists            | False       | False       | False       | False       | False     | False     | True      | True      | True      | True      | True      |
| has_xP                          | False       | False       | False       | False       | True      | True      | True      | True      | True      | True      | True      |
| null_kickoff                    | 0           | 0           | 0           | 0           | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| code_join_pct                   | 100.0       | 100.0       | 100.0       | 100.0       | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     |
| position_source                 | players_raw | players_raw | players_raw | players_raw | merged_gw | merged_gw | merged_gw | merged_gw | merged_gw | merged_gw | merged_gw |
| dropped_exact_dups              | 0           | 0           | 0           | 0           | 0         | 0         | 0         | 0         | 0         | 10        | 0         |
| dropped_postponed_placeholders  | 0           | 0           | 0           | 59          | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| dup_element_fixture_after_clean | 0           | 0           | 0           | 0           | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| fixtures_without_2_teams        | 0           | 0           | 0           | 0           | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| rows_clean                      | 23679       | 22467       | 21790       | 22501       | 24365     | 25447     | 26505     | 29725     | 27605     | 29747     | 6562      |
| max_round                       | 38          | 38          | 38          | 47          | 38        | 38        | 38        | 38        | 38        | 38        | 10        |
| fixtures                        | 380         | 380         | 380         | 380         | 380       | 380       | 380       | 380       | 380       | 380       | 100       |
| double_gw_player_rows           | 573         | 670         | 656         | 188         | 1437      | 2217      | 1548      | 983       | 374       | 409       | 0         |
| fixtures_out_of_gw_order        | 0           | 0           | 0           | 0           | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| goal_reconcile_pct              | 100.0       | 100.0       | 100.0       | 100.0       | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     | 100.0     |
| midfwd_rows                     | 13716       | 12628       | 11851       | 12318       | 12971     | 13917     | 14531     | 16701     | 15268     | 16587     | 3698      |
| midfwd_appeared_pct             | 46.41       | 48.93       | 52.1        | 51.05       | 47.35     | 44.19     | 46.79     | 40.51     | 45.91     | 40.85     | 49.62     |
| usable_rows                     | 6366        | 6179        | 6174        | 6288        | 6142      | 6150      | 6799      | 6765      | 7009      | 6775      | 1835      |
| p_goal_all                      | 5.66        | 6.1         | 6.66        | 6.3         | 5.73      | 5.65      | 5.64      | 5.47      | 5.64      | 4.73      | 5.54      |
| p_goal_appeared                 | 12.21       | 12.46       | 12.78       | 12.34       | 12.1      | 12.8      | 12.05     | 13.5      | 12.28     | 11.57     | 11.17     |
| xg_starts_first_round           | nan         | nan         | nan         | nan         | nan       | nan       | 16.0      | 1.0       | 1.0       | 1.0       | 1.0       |
| xg_starts_rounds_masked         | nan         | nan         | nan         | nan         | nan       | nan       | 14.0      | 0.0       | 0.0       | 0.0       | 0.0       |
| usable_rows_with_xg             | nan         | nan         | nan         | nan         | nan       | nan       | 4393.0    | 6765.0    | 7009.0    | 6775.0    | 1835.0    |
| p_goal_starter                  | nan         | nan         | nan         | nan         | nan       | nan       | 15.19     | 17.28     | 16.01     | 14.98     | 15.24     |
| p_goal_sub                      | nan         | nan         | nan         | nan         | nan       | nan       | 5.72      | 6.22      | 5.54      | 5.21      | 4.26      |
| starter_share_of_apps           | nan         | nan         | nan         | nan         | nan       | nan       | 65.79     | 65.78     | 64.43     | 65.12     | 62.94     |
| xg_null_pct_appeared            | nan         | nan         | nan         | nan         | nan       | nan       | 35.39     | 0.0       | 0.0       | 0.0       | 0.0       |
| goals_over_xg_midfwd            | nan         | nan         | nan         | nan         | nan       | nan       | 0.95      | 1.01      | 1.0       | 0.98      | 0.92      |

Notes on columns:
- `position`, `team`: there is no per-row column before 2020-21. Position comes from `players_raw.element_type` (end-of-season label). **Team is derived from the fixture for every season** (the fixture's other team, not the opponent). That stays correct through mid-season transfers, unlike `players_raw.team`.
- 2019-20 `max_round` = 47: the post-COVID restart is numbered GW39–47 in this archive. Always order by `kickoff_time`.
- `fixtures_out_of_gw_order` = 0. In this archive, `round` is the gameweek a match was actually *played* in, so postponements show up as double gameweeks (`double_gw_player_rows`). We still order by kickoff, never by GW.
- `xP` (2020-21+) is leaky (it includes information from the match). It is never loaded into the processed table.
- 2024-25 has FPL "assistant manager" rows (`mng_*` columns, a non-MID/FWD position). The MID/FWD filter excludes them.

## Cross-season player identity (persistent `code`)

| from    | to      |   players_from |   carried_over |   pct_of_to |
|:--------|:--------|---------------:|---------------:|------------:|
| 2016-17 | 2017-18 |            683 |            435 |        67.2 |
| 2017-18 | 2018-19 |            647 |            421 |        67.5 |
| 2018-19 | 2019-20 |            624 |            430 |        64.6 |
| 2019-20 | 2020-21 |            666 |            455 |        63.8 |
| 2020-21 | 2021-22 |            713 |            466 |        63.2 |
| 2021-22 | 2022-23 |            737 |            467 |        60   |
| 2022-23 | 2023-24 |            778 |            526 |        60.8 |
| 2023-24 | 2024-25 |            865 |            513 |        63.8 |
| 2024-25 | 2025-26 |            804 |            534 |        63.5 |
| 2025-26 | 2026-27 |            841 |            482 |        71.7 |

Within a season, no `code` maps to more than one `element` (checked).

## football-data.co.uk ↔ FPL fixture join

| season   |   fd_matches |   fpl_fixtures |   matched |   pending_in_fpl_archive |   unmatched |   dup_keys |   score_mismatch |   date_mismatch_gt1d | fd_has_match_xG   |
|:---------|-------------:|---------------:|----------:|-------------------------:|------------:|-----------:|-----------------:|---------------------:|:------------------|
| 2016-17  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2017-18  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2018-19  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2019-20  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2020-21  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2021-22  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2022-23  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2023-24  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2024-25  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2025-26  |          380 |            380 |       380 |                        0 |           0 |          0 |                0 |                    0 | False             |
| 2026-27  |          110 |            100 |       100 |                       10 |           0 |          0 |                0 |                    0 | True              |

Name map, FPL → football-data: Man Utd→Man United, Spurs→Tottenham, Sheffield Utd→Sheffield United, Coventry City→Coventry, Hull City→Hull, Ipswich Town→Ipswich. Odds columns are dropped on load (see DECISIONS.md).

## Spot checks (player–match rows)

The final score in each row was cross-checked against football-data.co.uk, an independent source. Goals were checked against widely reported results. **Minutes were not independently verified.**

| Season | Player | Match | min | goals | starts | xG | Check |
|---|---|---|---|---|---|---|---|
| 2017-18 | Sergio Agüero | Man City 5-1 Leicester (2018-02-10) | 90 | 4 | – | – | ✅ 4 goals |
| 2019-20 | Jamie Vardy | Southampton 0-9 Leicester (2019-10-25) | 90 | 3 | – | – | ✅ hat-trick |
| 2019-20 | Ayoze Pérez | Southampton 0-9 Leicester (2019-10-25) | 73 | 3 | – | – | ✅ hat-trick |
| 2020-21 | Ollie Watkins | Aston Villa 7-2 Liverpool (2020-10-04) | 90 | 3 | – | – | ✅ hat-trick |
| 2022-23 | Erling Haaland | Man City 6-0 Nott'm Forest (2022-08-31) | 68 | 3 | NA (masked GW5) | NA | ✅ hat-trick |
| 2023-24 | Erling Haaland | Man City 5-1 Wolves (2024-05-04) | 82 | 4 | 1 | 2.11 | ✅ 4 goals |
| 2024-25 | Mohamed Salah | Southampton 2-3 Liverpool (2024-11-24) | 90 | 2 | 1 | 1.86 | ✅ 2 goals |

## Live snapshot collector

`scripts/fpl_snapshot.py` saves gzipped `bootstrap-static`, `fixtures` and `event-status` responses (about 210 KB per snapshot) under `data/raw/fpl_snapshots/YYYY/MM/DD/<UTC stamp>_*.json.gz`, plus a `manifest.jsonl` entry (sha256, current/next GW, deadline).
- Verified 2026-11-27: run 1 (`--force`) saved at 11:51:43Z. Run 2 (no flag, 3 s later) correctly skipped ("not due"). Run 3 (`--force`) saved at 11:51:47Z. The first snapshot was taken **before the GW12 deadline (2026-11-27 18:30Z)**.
- Cadence (the script decides; it's meant to run hourly): at least daily; every 3 h on deadline/match days; about every 50 min in the 3 h before a deadline. That works out to roughly 0.3–0.5 GB/yr. Snapshots are git-ignored but **can't be recreated, so back them up**.
- Scheduling template: `scripts/launchd/com.footballfanalystic.fpl-snapshot.plist` (macOS LaunchAgent, hourly). The Mac has to be awake for it to run.

## Not done in Phase 0
- Understat: deferred until after launch (decision 1).
- Verifying minutes independently for the spot checks.
