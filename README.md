# FootballFanalystic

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

## Live forecasts (Step 1 of Phase 2)
| Script | Does |
|---|---|
| `scripts/fetch_raw.py` | Downloads the vaastav archive + football-data files (`--all` for a fresh clone); conditional GETs, generic UA |
| `scripts/live_forecast.py` | Gap-fills finished GWs missing from the archive (FPL `element-summary/{id}`), re-runs both audits, refuses on incomplete data, builds point-in-time features at the next deadline and **appends** P(score \| plays) for every MID/FWD, h=1–3, to `forecasts/archive.csv` |

- `forecasts/archive.csv` is append-only (`tests/test_archive.py` fails if a row committed at HEAD changed). Columns are documented in the `live_forecast.py` docstring and in DECISIONS D11.
- `forecasts/runs.jsonl`: one provenance line per run (input hashes, gap-fill, refusals).
- `forecasts/models/<model_version>.json`: the frozen live model, so every machine publishes the same numbers. From 2026-11-27 14:27Z (D14) that was `p2b.rl_frozen.v2_long.feat-v2.fit2526`: the v2-long base model's coefficients plus the RL agent's Q-table. Once D15 is pushed it is `p2c.rl_frozen.v2_long.feat-v2.ev-centred.dq.fit2526` (the same base, the two double-Q tables and the evidence centring constants). Each run replays the agent over the season so far and publishes `p = sigmoid(logit(p_base) + b)`.
- Scheduling: `.github/workflows/live-forecast.yml` (every 3 h; the commit is the independent timestamp), backup `scripts/launchd/com.footballfanalystic.live-forecast.plist` (runs `--backup`: appends only if GitHub's copy lacks the forecast; never commits). `.github/workflows/fpl-api-probe.yml` checks the FPL API answers from Actions.

```bash
.venv/bin/python scripts/live_forecast.py --dry-run   # everything except the append
.venv/bin/python scripts/live_forecast.py
```

## Phase 2 (RL belief-update agent, E2)
| Script | Does |
|---|---|
| `scripts/rl.py` | Environment (decision timing, evidence, 81-cell state, reward) and tabular Q-learning |
| `scripts/run_phase2.py` | `val` (tune on 2024-25, freeze `reports/phase2_config.json`) and the one-time `final-test --confirm-final` on 2025-26 |

## Phase 2b (base model v2 + RL on a long-run base, E3/E4)
| Script | Does |
|---|---|
| `scripts/run_phase2b.py` | `val` (tune on 2024-25, freeze `reports/phase2b_config.json`); `final-test --confirm-reuse-test D12` (2025-26, its 3rd and last use, logged in `reports/test_season_uses.json`); `check-2627 --through-gw N` (untouched 2026-27 rows, each scored once); `live-card` (freeze the live model, D14) |

## Phase 2c (centred evidence + double Q-learning, E5)
| Script | Does |
|---|---|
| `scripts/run_phase2c.py` | `register` (pre-register the selection rule and live-switch criteria in `reports/phase2c_config.json`, once); `val` (arms raw/centred evidence × Q/double Q on 2024-25; checks that the E4 arm reproduces E4 exactly); `check-2627 --through-gw N` (2026-27 GWs not yet scored by Phase 2c; own ledger `reports/phase2c_2627_ledger.json`; GW1–11 "seen once", GW12+ "untouched"); `live-card` (only if the criteria were met, D15). No 2025-26 command. |

The mistakes made along the way, and what they taught, are in `docs/EXPERIMENTS.md` → "Mistakes and lessons".

See `docs/DECISIONS.md`, `docs/DATA_AUDIT.md`, `docs/EXPERIMENTS.md`.

## Attribution
Fantasy Premier League data © The Premier League (official FPL API, non-commercial use). Historical FPL data: vaastav/Fantasy-Premier-League. Results: football-data.co.uk.
