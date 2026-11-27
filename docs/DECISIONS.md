# Decisions log

Newest first. Each entry gives the decision, the date, why, and what would reopen it.

---

## D11 — Live forecast pipeline (2026-11-27)
- **Gap-fill (user decision):** every finished GW (`finished` and `data_checked`) missing from the vaastav archive is fetched from FPL `element-summary/{id}` for all players, converted to `merged_gw.csv` columns (+ `code`), and merged by `audit_fpl_archive.py`, de-duplicated on (`code`, `fixture`) with the archive winning. Both audits are re-run. The job **refuses** to forecast if any audit fails or a finished fixture is still missing. Requests: generic UA, one at a time with a pause, responses cached per finished GW.
- If football-data.co.uk lags, team-strength features are one round stale: logged as a warning in `runs.jsonl`, not a refusal.
- **Issue time:** forecasts are issued before the next FPL deadline (real `deadline_time`, not the backtest proxy) for the next 3 GWs (h = 1–3), from rows with kickoff < deadline (re-asserted on live rows). All MID/FWD in `bootstrap-static` are forecast; the site shows the featured 20 (D6).
- **Archive** `forecasts/archive.csv`, append-only: `issued_at` (UTC run time), `deadline` (the next deadline at issue time), `gw` (target GW), `horizon`, `code`, `element`, `fixture`, `p` (published), `p_base`, `b`, `model_version`. The canonical forecast for a fixture is the latest one issued before its deadline (D3). A run appends nothing if its predictions equal the latest issue for the same deadline and model.
- **Live base model:** `p1.c_pooled_lr.feat-v1.fit2526` = Phase 1 model (c), same features and settings, refit on **every labelled row through 2025-26** (train + val + test; the test season had already been used). Its coefficients are frozen in `forecasts/models/`; runs load them, so GitHub Actions and the Mac publish identical numbers. Until the user approves the RL policy for live use: `p = p_base`, `b = 0`.
- First real forecast: issued 2026-11-27T13:16:11Z, before the GW12 deadline (18:30Z): 1,137 rows (379 players × GW12–14), after the GW11 gap-fill (674 rows, 10 fixtures) passed both audits.
- Reopen if: the user approves RL for live use (then `model_version` changes to a `p2.*` RL version and `b` becomes the agent's offset).

## D10 — Project name: FootballFanalystic (2026-11-27)
- The working name "Goalform" is retired. The project, site and GitHub repo are **FootballFanalystic**.
- Renamed everywhere outside `data/` and `.venv/`: README, DATA_AUDIT, User-Agent strings, the Wikimedia contact env var (now `FOOTBALLFANALYSTIC_CONTACT`) and the launchd job (`com.footballfanalystic.fpl-snapshot`).

## D8 — Stack (2026-11-27)
- Pipeline: Python + pandas + scikit-learn, writing JSON for the site.
- RL: NumPy tabular Q-learning (no deep-RL framework).
- Forecasts: append-only CSV committed to git (`issued_at`, `horizon`, `model_version`, …).
- Site: Astro static site on GitHub Pages.
- Scheduling: GitHub Actions cron, with the local launchd job as backup.

## D7 — RL layer = sequential MDP belief-update agent (2026-11-27)
- Output: `p = sigmoid(logit(p_base) + b)`, with the player offset `b` clipped to ±1.5.
- Each GW the agent picks a step size `α ∈ {0, .05, .1, .2, .4}` and updates `b ← b + α(evidence − b)`.
- State (tabular): evidence × surprise × minutes trend, discretised.
- Reward: `Brier(p_base) − Brier(p_agent)`; 0 when the player doesn't appear.
- Episode = one player-season. Tabular Q-learning, trained by chronological replay.
- Comparisons must include the best fixed α. Frozen and online policies are reported separately.
- Rejected: a contextual bandit (the problem is full-information, so a bandit adds nothing), and deep RL (too little data, too little time).

## D6 — Featured 20 for the first release (2026-11-27)
- The site's first release shows 20 featured MID/FWD.
- Candidates: FPL MID/FWD with ≥1 2026-27 appearance and status not `u`.
- Score: median daily English Wikipedia pageviews (`agent=user`), 2026-08-01 → 2026-11-29. Players are mapped to articles via the Wikipedia search API; the top ~40 mappings are checked by hand. The mapping CSV and the raw pageview JSON are saved.
- Take the top 20. Freeze on or after 2026-11-30, so the window is complete.
- Training and evaluation use **all** players. The featured slice is reported separately and labelled as a small, popularity-selected sample.

## D5 — Season split finalized (2026-11-27, after Phase 0 audit)
| Role | Seasons | MID/FWD appearances with xG |
|---|---|---|
| Train | 2022-23 **GW16–38 only** + 2023-24 | ~4.4k + ~6.8k ≈ 11.2k |
| Validate | 2024-25 | ~7.0k |
| Test (touch once) | 2025-26 | ~6.8k |
| Live | 2026-27 | forecasts issued before each deadline |

- 2022-23 GW1–15 have fake-zero xG/starts (DATA_AUDIT finding 2). Those rows can still feed *goals/minutes-only* rolling features (e.g. a player's goal rate going into GW16), but they are never treated as xG observations.
- Rolling features may look back across season boundaries via `code`. Splits are by **fixture kickoff time**, so no target row from a later split can feed a feature in an earlier one.
- Backtest protocol: at each historical GW deadline, issue forecasts for the next N GWs using only rows with `kickoff_time` < that deadline.
- Reopen if: Understat is added (could extend xG-based training back to 2014-15).

## D4 — Data handling rules (2026-11-27)
- Order by `kickoff_time` (UTC), never by GW or `round`.
- Player identity across seasons = FPL `code` (from `players_raw.csv`). `element` ids reset each season.
- Team = derived from the fixture, not `players_raw.team` (mid-season transfers).
- Never load `xP` (leaky). Never use football-data odds columns (they are near kickoff and break the multi-GW horizon; see D3).
- Archive defects are cleaned in `scripts/audit_fpl_archive.py`, and the audit fails loudly on any new kind.
- Snapshots in `data/raw/fpl_snapshots/` are the only source of point-in-time availability (`status`, `chance_of_playing_*`, `news`). They exist only from 2026-11-27 onward, so **backtests can't use availability features. Live forecasts can.**
- Licensing: non-commercial site. Attribute FPL/Premier League, vaastav/Fantasy-Premier-League, and football-data.co.uk. No club crests or FPL player photos.

## D3 — Forecast horizon: multi-gameweek (2026-11-27)
- For fun and learning, not betting-grade.
- Each forecast is stored with `issued_at` (UTC), `horizon` (GWs ahead: 1, 2, 3…) and `model_version`.
- The canonical "next GW" forecast is the latest one issued before the FPL deadline. Longer horizons are labelled lower confidence.
- Metrics are reported **per horizon**.
- Bookmaker odds and confirmed lineups are excluded, because they aren't available weeks ahead.

## D2 — Target: P(scores ≥1 | plays ≥1 minute) (2026-11-27)
- Training and evaluation use only MID/FWD player–fixture rows with `minutes > 0`. Non-appearances are excluded, not counted as "no goal".
- The site shows availability context next to the probability (FPL status, recent minutes and starts) and says in plain words that the number assumes the player plays.
- Caveat (quantified in the audit): starters score at ~15–17% and substitutes at ~4–6%. The headline mixes them, so recent start rate is a key input.
- RL blind spot: fixtures where the player doesn't appear give no reward.
- Base rate: about 12–13.5% per season (audit). Any model should beat this constant on log-loss and Brier.

## D1 — History and xG source (2026-11-27)
- Main models: 2022-23 onward, using Opta xG from FPL.
- 2016-17 → 2021-22 FPL seasons: only for simple goals/minutes baselines.
- Understat: deferred until after launch. If added, it is a separate xG model, never mixed with Opta xG in one feature.
- Team strength: football-data.co.uk results (joins at 100%; see audit). The 2026-27 file also has team match xG (`HxG`/`AxG`), which could serve as a live-season team-strength input. Not decided yet.
- Not used: FBref (no xG since about 2026-01-20), Sofascore/FotMob (ToS, private APIs), paid APIs.
