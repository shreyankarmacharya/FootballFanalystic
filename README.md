# Goalform (working name)

Forecasts P(a Premier League MID/FWD scores ≥1 goal in a fixture | they play). Non-commercial, for fun and learning.

## Setup
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## Phase 0 scripts
| Script | Does |
|---|---|
| `scripts/fpl_snapshot.py` | Timestamped FPL API snapshots (run hourly; it decides itself whether a snapshot is due) |
| `scripts/audit_fpl_archive.py` | Audits the vaastav archive → `data/processed/fpl_player_fixture.parquet` |
| `scripts/audit_football_data.py` | Joins football-data.co.uk results → `data/processed/team_fixtures.parquet` |

Raw downloads (`data/raw/fpl_archive/`, `data/raw/football_data/`) come from:
- https://github.com/vaastav/Fantasy-Premier-League (`data/<season>/gws/merged_gw.csv`, `players_raw.csv`, `teams.csv`, `fixtures.csv`, `master_team_list.csv`)
- https://www.football-data.co.uk/mmz4281/<yyYY>/E0.csv

## Phase 1 scripts (baselines + evaluation)
| Script | Does |
|---|---|
| `scripts/features.py` | Point-in-time features per MID/FWD player-fixture × horizon (1–3 GWs) → `data/processed/features.parquet` |
| `scripts/models.py` | (a) base rate, (b) shrunk player rate, (c) pooled LR, (d) partial-pooling LR (player effects, prior SD σ) |
| `scripts/evaluate.py` | Harness for any model that outputs `p`: Brier, log loss, ECE, reliability, gameweek-bootstrap CIs, paired Δ vs a reference, per horizon and slice |
| `scripts/run_phase1.py` | `val` (train → 2024-25, σ sweep) and the one-time `final-test` (already used; see EXPERIMENTS E1) → `reports/` |
| `scripts/select_featured.py` | Featured-20 selection from Wikipedia pageviews (D6): `map` → hand-check → `pageviews` → `freeze` (≥ 2026-11-30) |

```bash
.venv/bin/python scripts/features.py
.venv/bin/python -m pytest tests/ -q           # leakage + harness tests
.venv/bin/python scripts/run_phase1.py val
.venv/bin/python scripts/evaluate.py my_preds.parquet --ref a_base_rate   # code, season, fixture, horizon, [model,] p
```

See `docs/DECISIONS.md`, `docs/DATA_AUDIT.md`, `docs/EXPERIMENTS.md`.

## Attribution
Fantasy Premier League data © The Premier League. Historical FPL data: vaastav/Fantasy-Premier-League. Results: football-data.co.uk.
