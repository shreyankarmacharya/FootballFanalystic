# Decisions log

Newest first. Each entry gives the decision, the date, why, and what would reopen it.

---

## D16 — The supervised model is the forecaster; RL stays live as an honest experiment; no more RL work before launch (decided 2026-11-27, recorded 2026-12-05)
- **Decision (user, 2026-11-27, after E5):**
  1. **On the site, the supervised long-run model (v2_long) is presented as the forecaster.** It is the part that beats the baselines: v2_long b=0 vs v2_short is −1.2 / −5.7 / −5.7 ×10⁻³ log loss on untouched 2026-27 GW12–13 at h=1/2/3.
  2. **The Phase 2c agent (D15 card) stays live, unchanged.** RL still touches the published numbers (`p = sigmoid(logit p_base + b)`), so it is the honest experiment. It learned to almost never move b (α = 0 on ~95% of live decisions, mean b ≈ −0.005).
  3. **No more RL build work before launch.** That includes no lower-variance reward and no new state or arms. The learnings go into `docs/LEARNINGS.md` in the user's own voice.
- **Why:** the agent's action doesn't change the world, and every α's outcome is revealed afterwards. That is full information, so the problem is supervised learning in disguise. E2, E4 and E5 all find that RL ≈ or worse than b = 0: recent form, measured this way, is mostly noise.
- **Evidence since the decision (2026-12-05, untouched GW12–13, E4/E5 checks):**
  - C vs v2_long b=0: −0.58 / −0.26 / −0.00.
  - C vs the old D14 card: −4.9 / −8.2 / −8.9.
  - E4 RL vs b=0: +2.5 / +5.9 / +6.1.
  - This supports keeping C live and calling the supervised model the forecaster.
  - Only 2 gameweeks, so the CIs are not reliable.
- **Featured 20 frozen** (D6), 2026-12-05T08:04Z, `data/featured/featured20.csv`. Window 2026-08-01..2026-11-29, pageviews fetched 08:03Z, top 40 hand-checked (one new entrant, Bruno Guimarães, checked 2026-12-05). The top 20 are the same players as the provisional list, in a slightly different order. Slice report: E5 "Featured-20 slice".
- **Git history rewritten (2026-12-05):** every commit was rewritten and force-pushed to remove Claude co-author lines from the messages. File contents, authors and author/committer dates are unchanged, but all commit IDs changed. IDs cited in this log are the new ones, with the original in brackets. The originals stay in the user's local backup until it is deleted. GitHub's `pushed_at` times quoted in D14/D15 are from the original pushes, and the Actions run logs still record them.
- **Reopen if:** after launch, untouched gameweeks show C clearly worse than b = 0, or a post-launch project revisits RL. A lower-variance reward is still the first candidate.

---

## D15 — Phase 2c: centred evidence + double Q-learning; live switch on pre-registered criteria (2026-11-27; supersedes D14 once pushed)
- **User decisions (Phase 2c brief, 2026-11-27):**
  1. Scope = the M3 fix (centred evidence) + double Q-learning. A lower-variance reward is deferred.
  2. New versions may be scored on 2026-27 GW1–11, labelled **"2026-27 GW1–11, seen once"** (Phase 2b's check had scored those rows once). GW12+ stays untouched. **2025-26 is not scored at all.**
     - Interpretation used: "not used" means "not scored". Models are still *fit* on 2022-23 GW16+ … 2025-26 for the 2026-27 check and the live card, exactly as D11/D14 (`…fit2526`).
  3. **Live switch:** if the chosen Phase 2c config meets the pre-registered criteria on validation, it replaces the live card. Commit and push only with the user's OK.
- **Arms** (all on `v2_long`, k = 5; everything else as D13: state, α set, reward, 50 passes, ε schedule, per-deadline batch step 0.05, online ε 0.05, timing guards):

  | arm | evidence | learner |
  |---|---|---|
  | e4 | raw (D9) | Q | must reproduce E4 exactly |
  | A | raw | double Q |
  | B | centred | Q |
  | C | centred | double Q |
  | fixed α | raw and centred | none, α ∈ {.05, .1, .2, .4} × W |

  Grid per RL arm: W ∈ {3, 5, 8} × γ ∈ {0.8, 0.9, 0.95}, 5 seeds.
- **Centred evidence** (`rl.Env.e(W, centre)`, `rl.fit_centre`):
  - `e_c = clip(clip(e_raw, ±1.5) − c[W, role], ±1.5)`, one constant per role tertile, fit in the **training** environment only (out-of-fold `p_base`; `e_raw` does not depend on `b`).
  - Decisions with no appearance in the window keep `e = 0` (3.6% of training decisions).
  - **Deviation from the brief, decided before any Phase 2c validation result, from training-env numbers only:** the brief's `c = mean(clip(e_raw))` leaves the training mean of `e_c` at −0.031 (W = 3), −0.017 (W = 5) and −0.010 (W = 8), because the re-clip trims the positive tail again. W = 3 misses the brief's target of |mean| < 0.02. So `c` is the **fixed point** that solves `mean(e_c) = 0` per role in the training env (`method = "fixed_point"`, bisection).
  - Surprise is not centred: it is bucketed at training quantiles, so a constant shift is absorbed.
  - The constants are stored in the live card (`rl.centre`).
- **Double Q** (`learner = "double_q"`, Q shape (2, 81, 5)):
  - within each deadline batch, a seeded coin flip per sample picks the table it updates; each table takes one 0.05 step per visited cell toward the mean target of *its* samples;
  - QA's target is `r + γ·QB[s′, argmax QA[s′]]`, and symmetrically for QB; terminal targets are `r`;
  - behaviour, frozen and live actions use `argmax(QA + QB)`, with ties going to the smallest α.
  - The defaults (`evidence = raw`, `learner = q`) reproduce E2 and E4 bit-identically (tested).
- **Pre-registered** in `reports/phase2c_config.json` at **2026-11-27T16:33:13Z**, before the validation run (started 16:33:29Z). A hash guards the block, and `register` refuses a second write.
  - **Selection:** among the *new* arms A, B, C (e4 is the incumbent, the reference for criterion 1), the (arm, W, γ) with the lowest 5-seed mean validation log loss over h = 1..3, frozen policy. Online only if lower at that config (as E4). Live seed = 0.
  - **Live switch only if all three hold on validation:**
    1. 5-seed mean val log loss < the live config's (E4 frozen W3 γ0.8, reproduced exactly: 0.337865);
    2. 5-seed mean `b` on the validation rows within ±0.03;
    3. 5-seed mean p at h = 1 within 0.2 points of v2_long b = 0.
- **Result (E5):**
  - **Selected: arm C (centred + double Q), W = 8, γ = 0.95, frozen** (frozen 0.33509 vs online 0.33611).
  - All three criteria hold: (1) 0.33509 < 0.33787; (2) mean `b` −0.0029; (3) mean p at h = 1 is 0.1351 vs 0.1353.
  - Plainly: the selected agent almost never moves. α = 0 on 98% of validation decisions, `b ≠ 0` on 6% of rows. It is ≈ v2_long b = 0 (+0.03 ×10⁻³ on val), so criteria 2 and 3 hold largely because it barely acts.
  - On **2026-27 GW1–11 (seen once)** it is +0.64 / +1.32 / +1.23 ×10⁻³ (h = 1/2/3) *worse* than the actual live model (E4 seed 0), with no seed's CI excluding 0. E4's seed 0 was its luckiest seed there.
- **`model_version` = `p2c.rl_frozen.v2_long.feat-v2.ev-centred.dq.fit2526`:**
  - base = v2-long, identical coefficients to D14's card;
  - RL = arm C's two Q-tables (seed 0) and centring constants `c = (−0.427, −0.111, −0.016)` for (mostly sub, mixed, mostly starts), with W = 8; trained on all four seasons with out-of-fold `p_base`;
  - card: `forecasts/models/p2c.rl_frozen.v2_long.feat-v2.ev-centred.dq.fit2526.json`, written by `run_phase2c.py live-card`. It equals the 2026-27 check's seed-0 run, and a rerun verifies the refit.
  - `live_forecast.py` reads the evidence mode, centring constants and one or two Q-tables from the card, and takes `model_version` from the card. `tests/test_live_rl.py` replays both the D14 and the D15 card at the GW11 deadline and reproduces each backtest exactly.
  - D14's card stays in `forecasts/models/` (archive provenance, replay test).
- **Mac dry run** (2026-11-27T16:38:57Z, worktree): 1,137 rows (379 players × GW12–14), mean `b` −0.0049 and 10.8% of rows with `b ≠ 0`, against −0.155 and 79% for the live D14 issue.
- **First issued forecast:**
  - landed after the GW12 deadline (18:30Z), so GW12's canonical forecast stays the D14 one: `main` fast-forwarded to `a1a98c2` (originally `78a56d7`), GitHub `pushed_at` 2026-11-27T18:36:41Z;
  - issued by GitHub Actions run 46050847235 (workflow_dispatch) at **2026-11-27T18:38:20Z**, for GW13–15 (GW13 deadline 2026-12-01T18:30Z);
  - 1,137 rows (379 players × GW13–15); mean `b` −0.0049, 10.8% of rows with `b ≠ 0`, 187 decisions at this deadline (α = 0 on 95.2% of them);
  - committed as `0587f89` (originally `2596a2f`) at 18:38:27Z; GitHub `pushed_at` **2026-11-27T18:38:28Z**;
  - a Mac dry run from the main checkout at 18:37:12Z gave the same row count, GWs and `p` / `p_base` / `b` summary statistics.
- Reopen if: a lower-variance reward is tried (deferred), or GW12+ (untouched) says the switch was wrong. Any new version is scored only on 2026-27 GWs that `phase2c_2627_ledger.json` has not scored.

## D14 — Live forecast switched to RL on v2-long (2026-11-27; user requirement, supersedes D11's "b = 0")
- **Decision (the user's, given in the Phase 2b brief before E4 ran):** RL must affect the published probabilities, so after E4 the live forecast switches to the best RL configuration **even if it underperforms**. It does underperform (E4): about +2 ×10⁻³ log loss vs the supervised v2_short at h=1. That is stated here plainly.
- **`model_version` = `p2b.rl_frozen.v2_long.feat-v2.fit2526`:**
  - `p_base` = v2-long (E3, k = 5), refit per horizon on every labelled row through 2025-26 (train + val + test, as in D11);
  - `b` = the agent's offset, from the Phase 2b Q-table (W = 3, γ = 0.8, role state, seed 0), trained on all four seasons with out-of-fold `p_base`;
  - **frozen**, not online, because frozen had the lower mean validation log loss on 2024-25 (0.33787 vs 0.33803, 5 seeds) at the chosen configuration.
  - Card: `forecasts/models/p2b.rl_frozen.v2_long.feat-v2.fit2526.json` (coefficients, Q-table, bin edges, config), written by `run_phase2b.py live-card`. A rerun checks that a refit reproduces it.
- **How a live run gets `b`:** the agent replays the 2026-27 season so far with the same environment code as the backtests, then makes one more decision at the next deadline. Decisions happen at each past GW deadline, with state from appearances with kickoff < deadline (asserted). `p = sigmoid(logit(p_base) + b)`; `b` applies to h = 1–3. `runs.jsonl` logs the number of decisions, the α shares at this deadline, mean `b` and the share of nonzero `b`.
  - `tests/test_live_rl.py` checks that this live code, run at a past deadline with later rows deleted, reproduces the backtest exactly.
- **Archive:** append-only and unchanged in format. Old `p1.*` rows stay as issued. The canonical forecast is still the latest issued before the deadline (D3), so for GW12 it is now the RL one.
- GitHub Actions and the Mac backup run the same script and card, so they publish identical numbers. After the switch, the Mac's dry run reproduced the Actions forecast exactly ("inputs unchanged").
- **First RL-issued forecast:**
  - issued by GitHub Actions run 46015944482 at **2026-11-27T14:27:18Z**, before the GW12 deadline (18:30Z);
  - 1,137 rows (379 players × GW12–14); mean `b` −0.155, 79% of rows with `b ≠ 0`, 187 decisions at this deadline;
  - committed as `ad2fbdf` (originally `d4cb629`) at 14:27:28Z; GitHub `pushed_at` **2026-11-27T14:27:29Z**.
- **Known issue carried live:** the downward bias of the evidence signal (M3) lowers published probabilities by about 1 point on average.
- Reopen if: the evidence signal is recentred (M3) or the user wants a different live model. Any change gets a new `model_version`, and its evaluation must use 2026-27 rows not yet scored (D12).

## D13 — RL redesign on a long-run base (2026-11-27; amends D9)
- **Base under the agent: `v2_long`** (E3), with long-run scoring rates only (last 38 appearances, shrunk with k = 5 pseudo-90s, chosen on 2024-25) plus team/opponent/home/position and playing time (start rate, expected minutes per appearance). It has no short scoring-form windows, so the agent is the only component reacting to recent form (fixes M1).
- **State: the minutes-trend bucket is replaced by a role bucket**: shrunk start rate (last 10 squad rows), tertiles of the training environment, giving 0 = mostly sub, 1 = mixed, 2 = mostly starts. The state is now evidence count × surprise (vs the agent's own forecasts) × role × `b` bucket = 81 cells.
- **Unchanged from D9:** evidence, the `b` update rule and clip, the α set, the Brier-improvement reward, the episodes, the timing guards, the per-deadline-batch Q step, 50 passes, ε schedule, 5 seeds, out-of-fold `p_base` in training.
- **Tuned on 2024-25 only:** W ∈ {3, 5, 8}, γ ∈ {0.8, 0.9, 0.95}, fixed α ∈ {.05, .1, .2, .4}. Chosen: RL W = 3, γ = 0.8; fixed α = 0.05, W = 3. Frozen at 14:20:31Z in `reports/phase2b_config.json`.
- **Code:** `rl.build_env(..., aux_col="start_rate")`. Phase 2's `run_phase2.py` still uses the default `mins_trend`, so E2 stays reproducible.
- **Result (E4):** the double count is gone, but RL still does not beat v2_short or b = 0. M3 is the leading explanation.
- Reopen if: M3 is fixed, or the state gets new information such as opponent or availability. Either needs fresh, unscored 2026-27 rows to judge.

## D12 — Reuse 2025-26 as the Phase 2b test season; retrain everything (user decision, 2026-11-27)
- **Decision (the user's):** Phase 2b (base model v2 + redesigned RL, E3/E4) reuses 2025-26 as its test season, and every model is retrained from scratch. In the user's words: "This is a fun, learning, experimental project for me, not a scientific paper."
- **Consequence, plainly:** the people designing Phase 2b have already seen 2025-26 results twice (Phase 1 at 12:31Z, Phase 2 at 13:21Z). The E2 finding that motivated the redesign (the offset hurts starters, helps subs) *came from* 2025-26. So the 2025-26 scores of Phase 2b may be optimistic: the design was nudged by that season. They are not a clean out-of-sample test.
- **Mitigations:**
  - Every 2025-26 number from Phase 2b is labelled **"2025-26, used as test 3 times"**.
  - Phase 2b also reports an **untouched check on 2026-27** (forecastable rows with outcomes, GW1 onward, never used for evaluation before). Each 2026-27 row is evaluated at most once: `run_phase2b.py check-2627` records which gameweeks it has scored and only scores new ones. At the time of the first check only GW1–11 had outcomes; GW12 is scored separately once it is `data_checked`.
  - Selection (features, W, γ, fixed α, online vs frozen, live seed) is done on **2024-25 validation only** and frozen in `reports/phase2b_config.json` before 2025-26 or 2026-27 is touched.
- **Guard:** `run_phase2b.py final-test` refuses to run without `--confirm-reuse-test D12`. The ledger `reports/test_season_uses.json` records every use of 2025-26 (Phase 1, Phase 2, Phase 2b). The script refuses if the ledger already holds 3 uses: a **4th use needs a new decision** (a new D-number) and a code change, not a flag.
- Reopen if: a fresh season is available as a clean test (2026-27 at season end).

## D11 — Live forecast pipeline (2026-11-27)
- **Gap-fill (user decision):** every finished GW (`finished` and `data_checked`) missing from the vaastav archive is fetched from FPL `element-summary/{id}` for all players, converted to `merged_gw.csv` columns (+ `code`), and merged by `audit_fpl_archive.py`, de-duplicated on (`code`, `fixture`) with the archive winning. Both audits are re-run. The job **refuses** to forecast if any audit fails or a finished fixture is still missing. Requests: generic UA, one at a time with a pause, responses cached per finished GW.
- If football-data.co.uk lags, team-strength features are one round stale: logged as a warning in `runs.jsonl`, not a refusal.
- **Issue time:** forecasts are issued before the next FPL deadline (real `deadline_time`, not the backtest proxy) for the next 3 GWs (h = 1–3), from rows with kickoff < deadline (re-asserted on live rows). All MID/FWD in `bootstrap-static` are forecast; the site shows the featured 20 (D6).
- **Archive** `forecasts/archive.csv`, append-only: `issued_at` (UTC run time), `deadline` (the next deadline at issue time), `gw` (target GW), `horizon`, `code`, `element`, `fixture`, `p` (published), `p_base`, `b`, `model_version`. The canonical forecast for a fixture is the latest one issued before its deadline (D3). A run appends nothing if its predictions equal the latest issue for the same deadline and model.
- **Live base model:** `p1.c_pooled_lr.feat-v1.fit2526` = Phase 1 model (c), same features and settings, refit on **every labelled row through 2025-26** (train + val + test; the test season had already been used). Its coefficients are frozen in `forecasts/models/`; runs load them, so GitHub Actions and the Mac publish identical numbers. Until the user approves the RL policy for live use: `p = p_base`, `b = 0`.
- **Scheduling:** GitHub Actions (`live-forecast.yml`, every 3 h) is primary; its commit is the independent timestamp. FPL answered from Actions (probe 2026-11-27 13:28Z: bootstrap-static, fixtures, element-summary all HTTP 200). The first Actions run (13:37Z) reproduced the local forecast exactly from a clean runner. The local launchd job runs `--backup`: it appends only if `origin/main` lacks an identical forecast, and never commits. `runs.jsonl` records only runs that appended, refused or errored.
- First real forecast: issued 2026-11-27T13:16:11Z, before the GW12 deadline (18:30Z): 1,137 rows (379 players × GW12–14), after the GW11 gap-fill (674 rows, 10 fixtures) passed both audits.
- Reopen if: the user approves RL for live use (then `model_version` changes to a `p2.*` RL version and `b` becomes the agent's offset).

## D10 — Project name: FootballFanalystic (2026-11-27)
- The project, the site and the GitHub repo (public) are all named **FootballFanalystic**. No other name is used anywhere.
- GitHub Pages URL: `https://<username>.github.io/FootballFanalystic/`. Astro's `site`/`base` and README links must match it when the site is built.
- Names in use: User-Agent strings `FootballFanalystic…`, the Wikimedia contact env var `FOOTBALLFANALYSTIC_CONTACT`, and the launchd jobs `com.footballfanalystic.fpl-snapshot` and `com.footballfanalystic.live-forecast`.

## D9 — RL belief-update agent, refined (2026-11-27; refines D7)
- **Base model:** pooled LR (c) *without* permanent player effects (`p1.c_pooled_lr.feat-v1`; for live: D11).
  - Why: the RL offset `b` *is* the player-specific adjustment. Stacking static player effects (model d) underneath it would blur the with/without-RL comparison, because two layers would be doing the same job.
  - The Phase 1 test result (d ≈ c on 2025-26) had already been seen when this was chosen. It was **not** the basis for the choice; the reason above is.
- **Published probability:** `p = sigmoid(logit(p_base) + b)`, `b` clipped to ±1.5, `b = 0` at each season start.
- **Evidence** per appearance: `s = 0.5·y + 0.5·(1 − exp(−xG))`. Where xG is NA (2022-23 GW1–15, masked), `s = y` (goals only). Over the last W appearances (cross-season via `code`): `e = Σ(s − p_base) / Σ p_base(1 − p_base)`, clipped to ±1.5. In plain words, `e` is "how much more or less the player scored than the base model expected", on the logit scale.
- **Action:** `α ∈ {0, .05, .1, .2, .4}`; `b ← clip(b + α(e − b))`.
- **When the agent acts (implementation choice):** at the player's first GW of the season, and at every later GW where the player appeared since the last decision. Otherwise `b` carries over, so the agent never keeps nudging `b` without new evidence. The schedule depends only on past minutes, never on actions.
- **State:** 81 cells = 3×3×3×3 buckets:
  - evidence count (prior appearances, cross-season)
  - surprise vs the agent's **own** forecasts over the last W apps (same formula as `e`, with `p_agent` in place of `p_base`; apps from earlier seasons count with `b = 0`)
  - minutes trend
  - `b` bucket: down (< −0.1), near 0, up (> 0.1)
  - Edges for count, surprise and trend are tertiles of the training environment. The surprise edges come from the `b = 0` reference policy, because the agent's own distribution doesn't exist before training.
- **Reward:** `Brier(p_base) − Brier(p_agent)` summed over the player's h=1 appearances forecast under the `b` the action set. Fixtures where the player didn't appear give 0.
- **Timing guards (asserted in code and tested):**
  - the state uses only appearances with kickoff < deadline;
  - rewards come only from fixtures with kickoff ≥ the decision deadline, and before the next decision, so online updates use outcomes that exist.
- **Training environment p_base:** out-of-fold, leave-one-season-out over the fit seasons, so the agent learns on residuals that look like live ones. The evaluation season uses the base model fit on all fit seasons.
- **Algorithm:** tabular Q-learning, ε-greedy 0.3 → 0.05 (linear over passes), 50 chronological replay passes, 5 seeds, γ ∈ {0.8, 0.9, 0.95} tuned on validation, W ∈ {3, 5, 8} tuned on validation.
  - **Step-size implementation (deviation, with evidence):** all decisions taken at the same deadline form one batch, and each visited (state, action) cell takes **one** step of 0.05 toward the batch's mean TD target.
  - Why the alternatives were rejected:
    - *Per-sample steps of 0.05* (hundreds of players decide at the same deadline) failed the synthetic recovery test. In the noiseless informative world, 30–100 passes reached 77–121 total reward vs 131 for the best fixed α, and α = 0.4 was never the modal action.
    - *One step per whole pass* was too slow for values to propagate in 50 passes. In the null world, α = 0 was chosen for only 62% of decisions.
  - These were interactive development runs on `tests/test_rl.py`'s synthetic environment (seed 0). The committed tests are the reproducible evidence; see E2.
- **Comparisons (E2):** base rate; (c) with `b = 0`; best fixed α (α, W tuned on validation); frozen RL; online RL (ε = 0.05, the same per-deadline step, reported separately). All go through `evaluate.py` with paired gameweek-bootstrap CIs, per horizon and slice.
- **Test season:** one separate use via `run_phase2.py final-test --confirm-final` (Phase 1 had already used 2025-26 once). The script refuses a second run.
- **Live use:** not switched. `model_version` stays the base model and `b = 0` until the user approves. Given E2, the recommendation is **not** to switch.
- Reopen if: a richer state (e.g. start probability, opponent) or a different evidence signal is proposed. That would need a fresh validation season, not 2025-26 again.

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
