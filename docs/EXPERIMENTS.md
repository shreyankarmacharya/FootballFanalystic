# Experiments log

One entry per experiment. Include the date, `model_version`, the data split (see DECISIONS D5), features, metrics **per horizon** (log-loss, Brier, calibration) against the base-rate baseline, and the conclusion.

---

## Mistakes and lessons

Kept on purpose: the project is for learning, and the mistakes are part of the record. Newest last.

### M1 — Double-counted recent form (Phase 2, found 2026-11-27)
- **What happened.** The Phase 2 base model (pooled LR, `p1.c_pooled_lr.feat-v1`) already used *recent-form* features: shrunk xG/90 over the last 10 appearances, goals/90 over the last 20, minutes over the last 10 squad rows and a 3-vs-10 minutes trend. The RL agent's evidence `e` is "goals and xG over the last W = 3–8 appearances, compared with what the base model expected". Those are mostly the *same* appearances the base model had already looked at. So when the agent moved the offset `b` toward `e`, it was adding a second dose of recent form on top of the first. In plain words: the same hot streak was counted twice, and the second count was mostly noise.
- **How it was found.** E2: every offset policy, fixed α and RL (frozen or online), was *worse* than leaving `b = 0`, by ≈ +2–3 ×10⁻³ log loss on 2025-26, with CIs excluding 0. The best the RL agent learned was "mostly don't move" (α = 0 for 65–80% of test decisions). The slices pointed at the second cause: the offset helped substitutes (whom the base model over-predicts) and hurt starters, so it was partly patching a start/sub problem rather than learning player form.
- **What changes (Phase 2b, E3/E4, D13).**
  1. Each signal gets **one owner**. A new long-run base model (`v2-long`) uses only long-run scoring rates (≈ last 38 appearances, heavily shrunk), plus team/opponent/home/position and playing-time features. It has **no short scoring-form windows**. The RL agent is then the *only* component reacting to recent scoring form.
  2. The start/sub problem is fixed **in the base model**, where it belongs: expected minutes per appearance (last 10 appearances, shrunk) and an expected-xG-for-this-match feature, `λ = xG/90 × expected minutes/90 × team/opponent adjustment`, since P(goal) ≈ 1 − exp(−λ).
  3. The RL state uses the player's **role** (mostly starts / mixed / mostly sub) instead of the minutes trend, so the agent can learn different step sizes for starters and subs.
  4. **Lesson:** before stacking two learners, list what information each one sees. If both see the same inputs, the second one can only add noise or fix the first one's unrelated mistakes.

### M2 — Read an after-the-match slice as a model error (E1/E2, found in E3, 2026-11-27)
- **What happened.** E1 and E2 reported "substitutes are over-predicted (mean p ≈ 0.10 vs observed 0.055)" and treated it as a base-model flaw to fix with start-probability features. But the `starters` / `subs` slices use `started`: whether the player started *this* match. Nobody knows that at the deadline. Any honest forecaster that is unsure about the lineup will look too high on the players who turned out to be subs and too low on the ones who turned out to start, even if it is perfectly calibrated for what it can know.
- **How it was found.** E3 added *ex-ante* role slices: the start-rate band known at the deadline (< ⅓ / middle / > ⅔). By those, every model is close to calibrated. For example, v2_short at h=1 predicts 0.083 vs 0.077 observed for "mostly sub" players on 2024-25, and 0.189 vs 0.190 for "mostly starts". The expected-minutes features barely moved the ex-post sub gap (0.097 → 0.095), because the gap was never mainly a model error.
- **What changes.** Calibration claims are made on ex-ante slices. Ex-post `starters`/`subs` stay in the tables because they show *where* the loss comes from, but they are labelled "ex post". The E2 line "the offset helps subs" partly means "the offset pushed everyone down, and that happens to suit the ex-post subs" (see M3).
- **Lesson:** slice by information that existed when the forecast was made. Slicing by an outcome-related variable can make a calibrated model look broken.

### M3 — The RL evidence signal is biased downwards (D9 design, found in E4, 2026-11-27)
- **What happened.** The evidence `e` compares `s = 0.5·y + 0.5·(1 − exp(−xG))` with `p_base` on the logit scale and clips it to ±1.5. On 2024-25 (validation data only, computed after the test look):
  - `1 − exp(−xG)` averages 0.105, while players actually scored in 12.3% of appearances. 1 − exp(−xG) understates the chance of ≥1 goal, so `s` (0.114) sits below the scoring rate.
  - The clip is lopsided: one goal in 3 appearances already gives `e` > 1.5 (clipped in 9.7% of W = 3 windows), while the most negative `e` is about −1.2 (clipped 0.1%).
  - Together, mean `e` = −0.30 at W = 3 (median −0.68), and under the best fixed α the mean offset is `b` = −0.13.
- **Consequence.** Every offset policy drags forecasts *down*. In E4 the RL forecasts' mean p is ≈ 1 point below the base model's on 2025-26 and 2026-27. That suits the ex-post subs and hurts the ex-post starters, which is exactly the E2 and E4 slice pattern. The live forecast inherits it: mean `b` = −0.155 at the first RL issue.
- **What changes (Phase 2c, E5, D15).**
  - The evidence is **recentred**: `e_c = clip(clip(e_raw) − c[W, role])`, where `c` is fit in the training environment so that mean `e_c` = 0 there, per role (fixed point; the plain mean left −0.03 at W = 3).
  - A new null-world test uses real xG with `y ~ Bernoulli(p_base)`. Fit on half the players and checked on the other half, the centred mean is +0.005 / +0.021 / +0.030 (W = 3/5/8), while the raw mean is −0.20 at W = 3 (the canary). That proves the test can now see M3.
  - **Not fully fixed out of sample.** On validation 2024-25 the centred evidence still averages −0.08 / −0.10 / −0.12 (raw: −0.33 / −0.28 / −0.26), because the xG-vs-`p_base` gap shifts between seasons (see M4).
  - Centring alone (arm B) helped only a little; double Q helped much more (E5).
- **Lesson:** before an agent learns *how much* to trust a signal, check that the signal is unbiased under the null (here: when the base model is right, mean `e` should be ≈ 0). The synthetic null-world test (`tests/test_rl.py`) used `y` drawn from `p_base` and no xG, so it could not catch this.

### M4 — Blamed E4's loss mostly on the biased evidence; the bigger cause was chasing noise (found in E5, 2026-11-27)
- **What happened.** E4 and the Phase 2c brief named M3 (evidence biased low, so forecasts drift ~1 point down) as "the leading explanation" for the RL losing to b = 0. E5 separates the two candidate causes with separate arms:
  - fixing only the bias (arm B, centred evidence) moved the best val config from +2.80 to +1.31 ×10⁻³ vs b = 0;
  - fixing only maximisation bias (arm A, double Q) moved it to +0.13.
- On 2024-25 the downward drift was not even harmful *on average*. v2_long over-predicts that season (mean p 0.135 vs observed 0.123), and E4's drift happened to bring mean p to 0.123. E4 still lost ≈ 3 ×10⁻³, so the damage came from *which* players it moved (noise in 3-match windows), not from the level shift. That is also why centred fixed α is worse than raw fixed α on val (+1.49 vs +0.94): removing the drift removed an accidental season-level correction.
- **Second slip, in the brief's test design:** the null-world-with-xG test was specified as "constants fit on earlier seasons, |mean| < 0.05 on 2024-25". It failed (−0.054 / −0.059 / −0.065). Real xG carries that season's xG-vs-`p_base` gap even when `y` is synthetic, so no constant fit on earlier seasons can remove it. The test now asserts the strict check within seasons (independent players) and a weaker check across seasons (more than half the bias removed).
- **Lesson:** when two fixes are proposed for one failure, run them as separate arms before deciding which diagnosis was right. A "mean is off" story is easy to believe because it is visible in one number; variance-driven losses are invisible in averages.

---

## E1 — Pooling: none vs full vs partial, plus baselines (2026-11-27)

**Question.** Does giving each player their own effect help, and how much should it be shrunk?
- full pooling = (c), shared coefficients only
- no pooling = (d) with σ=10, player effects effectively unpenalised
- partial pooling = (d) with σ tuned on validation

**model_version** (`p1.<model>.feat-v1`):
- `p1.a_base_rate.feat-v1`: league base rate of the training rows
- `p1.b_shrunk_rate.feat-v1`: `(scored apps + m·p0[pos]) / (apps + m)` over the last 38 appearances. m=12, fit on train log loss (same for all h)
- `p1.c_pooled_lr.feat-v1`: logistic regression on the 13 shared features (standardised, C=1)
- `p1.d_partial_lr_s0.3.feat-v1`: (c) + player one-hot effects with an N(0, σ²) prior on the logit scale, σ=0.3. Players unseen in training get effect 0
- `p1.d_partial_lr_s10.feat-v1`: same, σ=10 ("no pooling")

**Data / split (D5).**
- Train: 2022-23 GW16+ and 2023-24, 11,158 appearances at h=1.
- Validate: 2024-25, 7,009.
- Test: 2025-26, 6,775.
- MID/FWD rows with minutes > 0 only (D2). One model fit per horizon. `xP` is never loaded.

**Features (`feat-v1`, `scripts/features.py`).**
- Every feature uses rows with `kickoff_time` < issue deadline. Deadline proxy = first kickoff of the GW − 90 min.
- Horizon h: issued at the deadline h−1 GWs before the target GW. GWs where the issue deadline would fall before the season are dropped.
- Player features:
  - shrunk xG/90 (last 10 appearances with real xG)
  - shrunk goals/90 (last 20 appearances)
  - shrunk start rate (last 10 squad rows; real `starts`, else proxy minutes ≥ 60)
  - mean minutes/90 (last 10 rows)
  - minutes trend (last 3 − last 10)
  - log(1 + prior appearances)
  - newcomer = no appearance before the season's first deadline
  - FWD flag, home flag
- Team features (football-data results): EW (half-life 10 matches) goals and shots on target, shrunk to league / promoted-team priors. They give team attack and opponent defence, each as log ratios to the league average.
- All shrinkage priors come from 2016-17 → 2021-22 only.
- **Leakage tests pass:** `.venv/bin/python -m pytest tests/ -q` gives 11 passed.
  - provenance: every source row kicked off before the deadline
  - future perturbation at 5 deadlines across all splits: features are bit-identical after scrambling every outcome at or after the deadline
  - canary: a deliberately leaky builder is detected
  - 300-row brute-force recomputation matches

**Evaluation (`scripts/evaluate.py`).**
- 95% CIs come from a gameweek-cluster bootstrap (B=2000).
- Δ values are **paired**: the same resampled gameweeks for both models. Negative = better.
- ECE uses 8 fixed bins.
- Full tables, including reliability tables, are in `reports/phase1_val.md` and `reports/phase1_test.md`.

### σ sweep on validation: log loss ×1000

σ was chosen on these numbers, so the validation score of σ=0.3 is optimistically biased.

| model              |      1 |      2 |      3 |   mean |
|:-------------------|-------:|-------:|-------:|-------:|
| c_pooled_lr        | 334.63 | 336.34 | 336.78 | 335.92 |
| d_partial_lr_s0.05 | 334.59 | 336.29 | 336.72 | 335.87 |
| d_partial_lr_s0.1  | 334.44 | 336.15 | 336.59 | 335.73 |
| d_partial_lr_s0.15 | 334.24 | 335.95 | 336.41 | 335.53 |
| d_partial_lr_s0.2  | 334.02 | 335.75 | 336.24 | 335.34 |
| d_partial_lr_s0.3  | 333.69 | 335.45 | 336.04 | 335.06 |
| d_partial_lr_s0.5  | 333.76 | 335.58 | 336.35 | 335.23 |
| d_partial_lr_s1    | 337.46 | 339.29 | 340.24 | 339    |
| d_partial_lr_s10   | 379.81 | 383.11 | 383.19 | 382.04 |
| d_partial_lr_s2    | 347.85 | 349.71 | 350.44 | 349.33 |

#### Validation 2024-25: all players

|   h | model             |    n | Brier                   | log loss                | ΔBrier vs (a) ×1000   | Δlog loss vs (a) ×1000   |    ECE |
|----:|:------------------|-----:|:------------------------|:------------------------|:----------------------|:-------------------------|-------:|
|   1 | a_base_rate       | 7009 | 0.1078 [0.1033, 0.1123] | 0.3727 [0.3612, 0.3844] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.006  |
|   1 | b_shrunk_rate     | 7009 | 0.0999 [0.0961, 0.1038] | 0.3411 [0.3304, 0.3518] | -7.85 [-9.71, -6.13]  | -31.62 [-37.43, -25.98]  | 0.0129 |
|   1 | c_pooled_lr       | 7009 | 0.0987 [0.0944, 0.1030] | 0.3346 [0.3227, 0.3466] | -9.09 [-11.17, -7.13] | -38.08 [-44.69, -31.45]  | 0.0117 |
|   1 | d_partial_lr_s0.3 | 7009 | 0.0984 [0.0941, 0.1026] | 0.3337 [0.3219, 0.3455] | -9.41 [-11.55, -7.45] | -39.03 [-45.63, -32.55]  | 0.0119 |
|   1 | d_partial_lr_s10  | 7009 | 0.1052 [0.1005, 0.1100] | 0.3798 [0.3618, 0.3991] | -2.57 [-4.89, -0.25]  | +7.09 [-4.62, +19.65]    | 0.0438 |
|   2 | a_base_rate       | 6822 | 0.1082 [0.1038, 0.1127] | 0.3738 [0.3624, 0.3853] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.0055 |
|   2 | b_shrunk_rate     | 6822 | 0.1005 [0.0966, 0.1043] | 0.3426 [0.3318, 0.3536] | -7.75 [-9.77, -5.94]  | -31.19 [-37.66, -25.20]  | 0.0114 |
|   2 | c_pooled_lr       | 6822 | 0.0991 [0.0949, 0.1034] | 0.3363 [0.3245, 0.3483] | -9.08 [-11.20, -7.01] | -37.49 [-43.99, -30.44]  | 0.0107 |
|   2 | d_partial_lr_s0.3 | 6822 | 0.0989 [0.0947, 0.1031] | 0.3355 [0.3235, 0.3474] | -9.37 [-11.56, -7.29] | -38.38 [-45.05, -31.49]  | 0.0098 |
|   2 | d_partial_lr_s10  | 6822 | 0.1059 [0.1013, 0.1103] | 0.3831 [0.3648, 0.4006] | -2.35 [-4.75, +0.12]  | +9.28 [-3.35, +21.96]    | 0.0435 |
|   3 | a_base_rate       | 6629 | 0.1081 [0.1035, 0.1126] | 0.3735 [0.3617, 0.3850] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.0056 |
|   3 | b_shrunk_rate     | 6629 | 0.1004 [0.0964, 0.1045] | 0.3424 [0.3315, 0.3533] | -7.65 [-9.51, -5.80]  | -31.12 [-37.29, -25.01]  | 0.0109 |
|   3 | c_pooled_lr       | 6629 | 0.0992 [0.0949, 0.1035] | 0.3368 [0.3242, 0.3493] | -8.85 [-10.95, -6.70] | -36.71 [-43.50, -29.66]  | 0.0101 |
|   3 | d_partial_lr_s0.3 | 6629 | 0.0990 [0.0947, 0.1033] | 0.3360 [0.3237, 0.3486] | -9.06 [-11.11, -6.93] | -37.45 [-44.13, -30.50]  | 0.011  |
|   3 | d_partial_lr_s10  | 6629 | 0.1059 [0.1011, 0.1106] | 0.3832 [0.3641, 0.4014] | -2.20 [-4.50, +0.26]  | +9.71 [-2.52, +23.26]    | 0.0452 |

#### Validation: slices, Δlog loss vs (a) ×1000 [95% CI]

|   horizon | model             | newcomers            | starters             | subs                 |
|----------:|:------------------|:---------------------|:---------------------|:---------------------|
|         1 | a_base_rate       | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         1 | b_shrunk_rate     | -23.9 [-33.4, -14.6] | -42.7 [-51.3, -34.7] | -11.6 [-17.4, -5.3]  |
|         1 | c_pooled_lr       | -32.7 [-43.4, -21.7] | -45.5 [-54.4, -36.3] | -24.6 [-30.6, -18.5] |
|         1 | d_partial_lr_s0.3 | -33.2 [-43.1, -23.1] | -46.9 [-55.9, -38.2] | -24.7 [-30.7, -18.7] |
|         1 | d_partial_lr_s10  | +14.5 [-8.5, +39.2]  | +6.8 [-7.6, +22.7]   | +7.6 [-6.9, +23.8]   |
|         2 | a_base_rate       | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         2 | b_shrunk_rate     | -22.2 [-32.2, -13.0] | -42.6 [-51.2, -33.9] | -10.6 [-16.5, -4.3]  |
|         2 | c_pooled_lr       | -31.6 [-43.9, -20.1] | -45.9 [-55.3, -35.7] | -22.2 [-28.5, -16.0] |
|         2 | d_partial_lr_s0.3 | -32.1 [-43.7, -21.4] | -47.1 [-56.6, -37.2] | -22.6 [-28.8, -16.4] |
|         2 | d_partial_lr_s10  | +15.7 [-8.2, +40.0]  | +9.4 [-5.8, +26.1]   | +9.0 [-5.6, +25.9]   |
|         3 | a_base_rate       | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         3 | b_shrunk_rate     | -21.9 [-30.8, -12.4] | -43.3 [-51.7, -34.8] | -8.9 [-14.8, -3.1]   |
|         3 | c_pooled_lr       | -31.4 [-42.6, -18.9] | -47.1 [-56.5, -37.5] | -17.8 [-24.2, -11.9] |
|         3 | d_partial_lr_s0.3 | -31.9 [-42.3, -20.1] | -47.9 [-57.0, -38.6] | -18.4 [-24.6, -12.7] |
|         3 | d_partial_lr_s10  | +13.3 [-10.6, +36.6] | +8.5 [-6.6, +24.9]   | +11.9 [-2.7, +27.3]  |

n per slice:

|   horizon |   newcomers |   starters |   subs |
|----------:|------------:|-----------:|-------:|
|         1 |        1227 |       4516 |   2493 |
|         2 |        1203 |       4397 |   2425 |
|         3 |        1177 |       4279 |   2350 |

observed rate per slice:

|   horizon |   newcomers |   starters |   subs |
|----------:|------------:|-----------:|-------:|
|         1 |       0.069 |      0.16  |  0.055 |
|         2 |       0.07  |      0.161 |  0.056 |
|         3 |       0.07  |      0.16  |  0.057 |

#### Test 2025-26 (final check): all players

|   h | model             |    n | Brier                   | log loss                | ΔBrier vs (a) ×1000   | Δlog loss vs (a) ×1000   |    ECE |
|----:|:------------------|-----:|:------------------------|:------------------------|:----------------------|:-------------------------|-------:|
|   1 | a_base_rate       | 6775 | 0.1024 [0.0978, 0.1073] | 0.3589 [0.3467, 0.3715] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.0108 |
|   1 | b_shrunk_rate     | 6775 | 0.0984 [0.0940, 0.1028] | 0.3404 [0.3286, 0.3524] | -4.06 [-5.54, -2.54]  | -18.49 [-23.35, -13.38]  | 0.0182 |
|   1 | c_pooled_lr       | 6775 | 0.0965 [0.0920, 0.1009] | 0.3319 [0.3196, 0.3444] | -5.98 [-7.42, -4.47]  | -26.96 [-32.35, -20.99]  | 0.0063 |
|   1 | d_partial_lr_s0.3 | 6775 | 0.0966 [0.0921, 0.1011] | 0.3319 [0.3194, 0.3441] | -5.88 [-7.31, -4.33]  | -27.00 [-32.36, -21.08]  | 0.0059 |
|   1 | d_partial_lr_s10  | 6775 | 0.1033 [0.0983, 0.1084] | 0.3847 [0.3670, 0.4033] | +0.88 [-1.05, +2.91]  | +25.86 [+16.08, +36.33]  | 0.0535 |
|   2 | a_base_rate       | 6596 | 0.1028 [0.0975, 0.1080] | 0.3597 [0.3460, 0.3731] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.0107 |
|   2 | b_shrunk_rate     | 6596 | 0.0991 [0.0941, 0.1036] | 0.3426 [0.3301, 0.3546] | -3.69 [-5.10, -2.24]  | -17.12 [-21.60, -12.27]  | 0.0191 |
|   2 | c_pooled_lr       | 6596 | 0.0974 [0.0925, 0.1022] | 0.3352 [0.3220, 0.3480] | -5.32 [-6.76, -3.88]  | -24.44 [-29.95, -18.83]  | 0.0083 |
|   2 | d_partial_lr_s0.3 | 6596 | 0.0975 [0.0926, 0.1022] | 0.3351 [0.3220, 0.3481] | -5.21 [-6.66, -3.72]  | -24.58 [-29.87, -18.86]  | 0.0091 |
|   2 | d_partial_lr_s10  | 6596 | 0.1037 [0.0983, 0.1089] | 0.3845 [0.3660, 0.4034] | +0.97 [-0.83, +2.90]  | +24.87 [+15.17, +34.89]  | 0.0524 |
|   3 | a_base_rate       | 6413 | 0.1026 [0.0974, 0.1077] | 0.3591 [0.3459, 0.3725] | +0.00 [+0.00, +0.00]  | +0.00 [+0.00, +0.00]     | 0.0108 |
|   3 | b_shrunk_rate     | 6413 | 0.0986 [0.0942, 0.1031] | 0.3411 [0.3297, 0.3528] | -3.97 [-5.24, -2.61]  | -18.06 [-22.03, -13.87]  | 0.0197 |
|   3 | c_pooled_lr       | 6413 | 0.0970 [0.0926, 0.1015] | 0.3338 [0.3217, 0.3460] | -5.56 [-6.92, -4.15]  | -25.35 [-30.34, -19.85]  | 0.0073 |
|   3 | d_partial_lr_s0.3 | 6413 | 0.0971 [0.0926, 0.1015] | 0.3335 [0.3214, 0.3458] | -5.49 [-6.81, -4.07]  | -25.63 [-30.34, -20.24]  | 0.0071 |
|   3 | d_partial_lr_s10  | 6413 | 0.1030 [0.0979, 0.1082] | 0.3821 [0.3635, 0.4006] | +0.46 [-1.19, +2.31]  | +22.96 [+13.36, +33.17]  | 0.0494 |

#### Test: slices, Δlog loss vs (a) ×1000 [95% CI]

|   horizon | model             | newcomers             | starters             | subs                 |
|----------:|:------------------|:----------------------|:---------------------|:---------------------|
|         1 | a_base_rate       | +0.0 [+0.0, +0.0]     | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         1 | b_shrunk_rate     | -14.2 [-24.0, -3.6]   | -21.2 [-27.6, -14.1] | -13.4 [-18.5, -7.7]  |
|         1 | c_pooled_lr       | -22.2 [-34.5, -9.5]   | -24.9 [-31.9, -17.1] | -30.8 [-36.5, -25.1] |
|         1 | d_partial_lr_s0.3 | -21.7 [-33.5, -9.5]   | -25.3 [-32.3, -17.5] | -30.2 [-35.6, -24.6] |
|         1 | d_partial_lr_s10  | +81.8 [+54.2, +109.2] | +41.4 [+27.4, +54.9] | -3.2 [-16.8, +11.1]  |
|         2 | a_base_rate       | +0.0 [+0.0, +0.0]     | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         2 | b_shrunk_rate     | -13.5 [-23.0, -3.4]   | -19.7 [-26.3, -13.1] | -12.3 [-17.7, -6.3]  |
|         2 | c_pooled_lr       | -21.3 [-32.8, -8.8]   | -22.1 [-30.0, -14.1] | -28.8 [-34.1, -23.5] |
|         2 | d_partial_lr_s0.3 | -20.9 [-32.0, -9.3]   | -22.6 [-30.4, -14.7] | -28.2 [-33.5, -22.9] |
|         2 | d_partial_lr_s10  | +76.8 [+51.5, +101.7] | +41.2 [+27.3, +55.8] | -5.7 [-18.4, +7.1]   |
|         3 | a_base_rate       | +0.0 [+0.0, +0.0]     | +0.0 [+0.0, +0.0]    | +0.0 [+0.0, +0.0]    |
|         3 | b_shrunk_rate     | -11.6 [-22.0, -1.5]   | -21.2 [-26.8, -15.4] | -12.2 [-18.1, -6.0]  |
|         3 | c_pooled_lr       | -20.5 [-32.1, -8.9]   | -24.5 [-31.6, -17.2] | -27.0 [-32.5, -21.4] |
|         3 | d_partial_lr_s0.3 | -20.6 [-31.5, -9.6]   | -25.0 [-32.2, -17.8] | -26.8 [-32.2, -21.5] |
|         3 | d_partial_lr_s10  | +74.9 [+47.8, +99.7]  | +39.1 [+25.5, +53.7] | -7.2 [-19.2, +4.8]   |

n per slice:

|   horizon |   newcomers |   starters |   subs |
|----------:|------------:|-----------:|-------:|
|         1 |        1485 |       4412 |   2363 |
|         2 |        1454 |       4296 |   2300 |
|         3 |        1420 |       4176 |   2237 |

observed rate per slice:

|   horizon |   newcomers |   starters |   subs |
|----------:|------------:|-----------:|-------:|
|         1 |       0.116 |      0.15  |  0.052 |
|         2 |       0.114 |      0.151 |  0.051 |
|         3 |       0.115 |      0.15  |  0.051 |


#### Pooling comparison, paired vs full pooling (c): validation 2024-25

| model             |   h |    n | ΔBrier vs c (×1000)   | Δlogloss vs c (×1000)   |
|:------------------|----:|-----:|:----------------------|:------------------------|
| a_base_rate       |   1 | 7009 | +9.09 [+7.13, +11.17] | +38.08 [+31.45, +44.69] |
| b_shrunk_rate     |   1 | 7009 | +1.24 [+0.41, +2.11]  | +6.46 [+3.40, +9.65]    |
| d_partial_lr_s0.3 |   1 | 7009 | -0.32 [-0.58, -0.06]  | -0.94 [-1.74, -0.07]    |
| d_partial_lr_s10  |   1 | 7009 | +6.52 [+4.21, +8.83]  | +45.18 [+32.74, +57.69] |
| a_base_rate       |   2 | 6822 | +9.08 [+7.03, +11.27] | +37.49 [+30.49, +44.29] |
| b_shrunk_rate     |   2 | 6822 | +1.33 [+0.41, +2.25]  | +6.30 [+2.57, +9.76]    |
| d_partial_lr_s0.3 |   2 | 6822 | -0.29 [-0.56, +0.00]  | -0.89 [-1.74, +0.03]    |
| d_partial_lr_s10  |   2 | 6822 | +6.73 [+4.44, +9.01]  | +46.77 [+34.04, +59.28] |
| a_base_rate       |   3 | 6629 | +8.85 [+6.74, +11.00] | +36.71 [+29.72, +43.57] |
| b_shrunk_rate     |   3 | 6629 | +1.19 [+0.24, +2.18]  | +5.58 [+1.65, +9.40]    |
| d_partial_lr_s0.3 |   3 | 6629 | -0.21 [-0.49, +0.08]  | -0.74 [-1.61, +0.14]    |
| d_partial_lr_s10  |   3 | 6629 | +6.64 [+4.44, +8.87]  | +46.41 [+34.34, +59.22] |

#### Pooling comparison, paired vs full pooling (c): test 2025-26

| model             |   h |    n | ΔBrier vs c (×1000)   | Δlogloss vs c (×1000)   |
|:------------------|----:|-----:|:----------------------|:------------------------|
| a_base_rate       |   1 | 6775 | +5.98 [+4.47, +7.42]  | +26.96 [+20.99, +32.35] |
| b_shrunk_rate     |   1 | 6775 | +1.92 [+1.04, +2.75]  | +8.47 [+4.68, +12.07]   |
| d_partial_lr_s0.3 |   1 | 6775 | +0.11 [-0.19, +0.41]  | -0.04 [-1.01, +0.94]    |
| d_partial_lr_s10  |   1 | 6775 | +6.86 [+5.10, +8.70]  | +52.82 [+42.99, +63.12] |
| a_base_rate       |   2 | 6596 | +5.32 [+3.90, +6.70]  | +24.44 [+19.15, +29.71] |
| b_shrunk_rate     |   2 | 6596 | +1.62 [+0.86, +2.38]  | +7.32 [+4.10, +10.60]   |
| d_partial_lr_s0.3 |   2 | 6596 | +0.10 [-0.18, +0.39]  | -0.14 [-1.15, +0.78]    |
| d_partial_lr_s10  |   2 | 6596 | +6.29 [+4.56, +8.02]  | +49.30 [+39.56, +59.26] |
| a_base_rate       |   3 | 6413 | +5.56 [+4.22, +6.90]  | +25.35 [+20.23, +30.51] |
| b_shrunk_rate     |   3 | 6413 | +1.59 [+0.86, +2.30]  | +7.29 [+4.01, +10.35]   |
| d_partial_lr_s0.3 |   3 | 6413 | +0.07 [-0.19, +0.33]  | -0.28 [-1.13, +0.59]    |
| d_partial_lr_s10  |   3 | 6413 | +6.03 [+4.23, +7.82]  | +48.30 [+37.86, +59.20] |

**Featured-20 slice:** not reported yet. The list can only freeze on or after 2026-11-30 (D6). Once it exists, the slice will be computed from the **saved, frozen predictions** (`data/processed/preds_val.parquet`, `preds_test.parquet`) with `scripts/evaluate.py`, with no refitting and no tuning. It will be logged here as a small, popularity-selected sample.

**Test-season use (recorded).**
- 2025-26 was used **once**, on 2026-11-27 at 12:31Z, via `run_phase1.py final-test --sigma 0.3 --confirm-final`.
- Configuration frozen beforehand: σ=0.3 from validation, all hyperparameters as above. Models were refit on train+val.
- `reports/phase1_test.md` now exists, and the script refuses to run again.
- Nothing was changed after seeing the test numbers.

**Conclusions.**
1. **Features carry real signal.**
   - Pooled LR (c) beats the base rate (a) at every horizon. On validation Δlog loss is −38 ×10⁻³ at h=1; on test it is −27 ×10⁻³. Every CI excludes 0.
   - (c) also beats the shrunk-rate baseline (b) on both seasons.
   - The gain shrinks only slightly from h=1 to h=3.
2. **No pooling overfits badly.**
   - σ=10 is worse than full pooling by ≈ +45–53 ×10⁻³ log loss on both seasons.
   - On log loss it is no better than the base rate on validation and worse than it on test. It is badly miscalibrated (ECE ≈ 0.04–0.05), and for newcomers it predicts a mean of about 3–4% (observed 7% on validation, 12% on test).
3. **Partial pooling (σ=0.3) ≈ full pooling.**
   - On validation it was slightly better (h=1 Δlog loss −0.9 [−1.7, −0.1] ×10⁻³; at h=2–3 the CIs include 0).
   - That gain **did not replicate on test** (−0.0 to −0.3 ×10⁻³, all CIs span 0).
   - The learned player effects look plausible: Hwang, Palmer, Kane, Isak and Haaland come out highest (`reports/phase1_val.md`). But at this data size they add essentially nothing beyond the shared features.
   - Static player effects are not worth their complexity in Phase 1. A time-varying player offset (the D7 RL `b`) remains the open question.
4. **Calibration.**
   - (c) and (d) over-predict substitutes: on validation, subs mean p ≈ 0.10 vs observed ≈ 0.055. This is because the model doesn't know whether a player will start, and the target conditions only on playing.
   - Validation, h=1: the mid bins (0.15–0.30) over-predict by 2–3 points, partly because 2024-25 scored below the training rate. The 0.40–0.60 bin is on target. On test (2025-26, h=1), every bin's observed rate for (c) falls within its 95% Wilson interval.
5. **Season shifts.**
   - The newcomer scoring rate was 6.9% in 2024-25 but 11.6% in 2025-26.
   - Overall rate: train 12.9%, val 12.3%, test 11.6%.
   - The base rate is fit on train, so it is slightly high on both later seasons.

**Base model for the RL layer (D7): `p1.c_pooled_lr.feat-v1`.** It is the simplest model that is not beaten.

---

## E2 — RL belief-update agent vs fixed step size vs base model (2026-11-27)

**Question.** Does a player-specific, time-varying offset `b` on top of the base model, moved by a learned step size (RL, D9), beat the base model alone? Does it beat the best *fixed* step size?

**Design.** All details are in D9. Summary:
- `p = sigmoid(logit(p_base) + b)`
- `b ← clip(b + α(e − b), ±1.5)`, with `α ∈ {0, .05, .1, .2, .4}`
- 81-cell state, Brier-improvement reward, one episode per player-season
- tabular Q-learning: 50 replay passes, ε 0.3→0.05, step 0.05 per deadline batch, 5 seeds

**model_version** (`p2.<model>.feat-v1`):
- `p2.a_base_rate.feat-v1`: base rate of the fit rows
- `p2.c_b0.feat-v1`: pooled LR (c) with `b = 0`. On test it reproduces Phase 1 (c) exactly (h=1 log loss 0.3319).
- `p2.fixed_a0.05_w3.feat-v1`: every decision uses α = 0.05, W = 3
- `p2.rl_frozen_s{0..4}.feat-v1`: greedy policy from the trained Q-table; no updates in the evaluation season
- `p2.rl_online_s{0..4}.feat-v1`: starts from the same Q-table and keeps updating as outcomes arrive (ε = 0.05)

**Data.**
- Validation run: fit = train (2022-23 GW16+, 2023-24); evaluate = 2024-25.
  - Training environment: 11,200 decisions in 918 player-seasons.
  - Evaluation environment: 7,173 decisions in 434 player-seasons.
- Final run: fit = train + val; evaluate = 2025-26.
  - Training environment: 18,373 decisions in 1,352 player-seasons.
  - Evaluation environment: 6,991 decisions in 474 player-seasons.
- Training-environment `p_base` is out-of-fold (leave one season out). Scored rows are MID/FWD with minutes > 0 (D2), the same rows as E1.

**Tests** (`.venv/bin/python -m pytest tests/ -q` → 19 passed):
- `tests/test_rl.py`
  - synthetic null world (true offsets 0): Q-learning picks α = 0 for > 80% of decisions and beats every fixed α > 0
  - synthetic regime-switching world (offsets N(0,1) redrawn every 5 GWs, noiseless signal): the best fixed α is 0.4; Q-learning makes 0.4 the modal action in high-surprise states and gets ≥ 90% of its reward
  - real-data timing: state < deadline ≤ reward kickoff < next decision
  - future perturbation: states, actions and `b` before a cutoff are unchanged when later outcomes are scrambled (fixed and frozen-Q policies)
- `tests/test_archive.py`: archive append-only

**Learner development note.** Two update rules were tried and rejected, on the synthetic environment only, before any validation run:
- one step of 0.05 per sample
- one step per whole pass

The numbers are in D9. Neither rule was ever run on real data.

### Validation 2024-25: tuning grids (mean log loss over h=1..3; Δ vs c_b0 ×10⁻³)

Fixed α (no α = 0 in the grid, since that is `c_b0` itself):

| W | α=0.05 | α=0.1 | α=0.2 | α=0.4 |
|---|---|---|---|---|
| 3 | **+2.10** | +5.34 | +11.32 | +21.38 |
| 5 | +2.76 | +6.48 | +13.09 | +22.61 |
| 8 | +2.67 | see `reports/phase2_val.md` | | |

RL, frozen policy, mean over 5 seeds (log loss, sd across seeds):

| W \ γ | 0.8 | 0.9 | 0.95 |
|---|---|---|---|
| 3 | +4.16 | +3.11 | +4.15 |
| 5 | +3.74 | +4.60 | +3.47 |
| 8 | +4.63 | +4.01 | **+3.11** |

Chosen and frozen in `reports/phase2_config.json` at 2026-11-27 13:20Z: fixed α = 0.05, W = 3; RL W = 8, γ = 0.95. (RL W=3 γ=0.9 tied to 4 decimals; `idxmin` took the later row.) **Every configuration was worse than `b = 0` on validation.** Selection only picked the least bad.

### Headline: Δ vs c_b0 (b = 0), all players, ×10⁻³, paired gameweek-bootstrap 95% CI (B = 2000)

Positive = worse than the base model. RL rows give the mean over 5 seeds [min, max of the seed point estimates]; per-seed CIs are in the reports.

| season | h | fixed α=0.05 Δlog loss | RL frozen Δlog loss, mean [seed range] | RL online Δlog loss, mean [seed range] |
|---|---|---|---|---|
| val 2024-25 | 1 | +2.23 [+0.62, +3.94] | +3.28 [+1.44, +6.47] | +4.35 [+3.03, +5.63] |
| val 2024-25 | 2 | +2.13 [+0.59, +3.82] | +3.15 [+1.48, +6.29] | +4.01 [+2.76, +5.44] |
| val 2024-25 | 3 | +1.95 [+0.45, +3.54] | +2.90 [+1.49, +5.69] | +3.54 [+2.46, +4.93] |
| **test 2025-26** | 1 | +2.23 [+1.01, +3.43] | +2.03 [+0.93, +3.33] | +2.73 [+2.17, +3.38] |
| **test 2025-26** | 2 | +2.32 [+1.07, +3.50] | +1.99 [+0.90, +3.27] | +2.62 [+2.25, +3.31] |
| **test 2025-26** | 3 | +2.13 [+0.94, +3.41] | +1.88 [+0.75, +3.33] | +2.54 [+2.06, +3.51] |

Test Brier Δ (×10⁻³, h=1):
- fixed: +0.49 [+0.15, +0.85]
- RL frozen: mean +0.28 (seeds +0.13 to +0.44; seed 0 CI [−0.01, +0.30])
- RL online: mean +0.49 (seeds +0.35 to +0.75)

On test, every RL-frozen seed's log-loss CI lies above 0 at h=1 and h=2. At h=3 one seed's lower bound is −0.14.

**RL frozen vs fixed α, paired** (post-hoc, computed from the saved frozen predictions `preds_p2_*.parquet`; no refit; `reports/phase2_*_rl_vs_fixed.csv`):
- test, h=1 Δlog loss ×10⁻³: seeds −1.30, +0.06, −0.25, −0.60, +1.10 (mean −0.20). **Every CI spans 0.**
- validation: mean +1.05 (seeds −0.79 to +4.24).
- **RL is not distinguishable from the best fixed α, and both are worse than not adjusting at all.**

**Slices (test, h=1, seed 0; full tables in `reports/phase2_test.md`).** The offset *helps* substitutes and *hurts* starters:

| slice | fixed Δlog loss | RL frozen s0 Δlog loss |
|---|---|---|
| subs | −2.11 [−3.60, −0.66] | −1.38 [−2.43, −0.38] |
| starters | +4.55 [+2.67, +6.62] | +2.16 [+1.08, +3.45] |
| newcomers | +2.23 [−0.75, +5.34] | +2.93 [−0.13, +6.54] |

This fits E1's finding that (c) over-predicts subs. The offset partly corrects a start/sub problem that belongs in the base model (start probability), not in a per-player belief.

**Action distribution** (share of decisions in the evaluation season):
- RL frozen chooses α = 0 for 35–61% of decisions on validation and **65–80% on test**.
- α = 0.4 is rare (0.1–6% on test).
- Q-tables, greedy α per state and visit counts: `reports/phase2_policy_{val,test}.json`. Heatmaps: `reports/phase2_policy_{val,test}.png`.

**`b` trajectories for the featured 20.** The list is still the **provisional** top 20 of `data/featured/ranking.csv`; it freezes on/after Nov 30 (D6).
- Files: `reports/phase2_b_traj_featured_test.{png,csv}`, covering 2025-26, frozen seed 0 and fixed α.
- Under the frozen policy, 12 of the 18 with 2025-26 decisions keep `b = 0` all season. The others move at most −0.15 (Gyökeres) and never go positive.
- The featured-20 **metric** slice is not reported: it waits for the frozen list and will be computed from these saved predictions.

**Test-season use (recorded).**
- 2025-26 was used for Phase 2 **once**: `run_phase2.py final-test --confirm-final`, started 2026-11-27 13:21:55Z, finished 13:22:01Z.
- This is separate from Phase 1's single use (12:31Z).
- Configuration was read from `reports/phase2_config.json` (frozen at 13:20Z). Before the run, the final-only plotting code was rehearsed on validation data; no test labels were looked at.
- `reports/phase2_test.md` now exists, and the script refuses to run again.
- Nothing was changed after seeing the numbers. The only later analysis is the paired RL-vs-fixed table above, from saved predictions.

**Seed spread** (frozen, test, h=1 Δlog loss vs c_b0 ×10⁻³): mean 2.03, sd 0.89, min 0.93, max 3.33. Online: mean 2.73, sd 0.48.

**Conclusions.**
1. **A time-varying player offset does not help this base model.**
   - Fixed α and RL, frozen or online, are all worse than `b = 0` by ≈ 2–3 ×10⁻³ log loss on test, with CIs excluding 0.
   - A likely reason: the base model already uses rolling xG/90, goals/90 and minutes. The evidence `e` re-counts the same recent form, so moving `b` toward it double-counts noise.
2. **RL ≈ best fixed α.** Frozen RL is slightly better than fixed α on test (mean −0.20 ×10⁻³), but every seed's paired CI spans 0. On validation it was slightly worse.
   - Its main learned behaviour is "mostly don't move" (α = 0 for 65–80% of test decisions). That is the right direction given conclusion 1, but not all the way to α = 0.
3. **Online updating made things a bit worse** than frozen on both seasons (exploration and noisy updates).
4. **Live recommendation:** keep `model_version = p1.c_pooled_lr.feat-v1.fit2526` with `b = 0`; do not switch to RL. The user decides.
   - The more useful next step is a base-model feature for start probability: the slice results show the offset is mostly patching starters vs subs.

---

## E3 — Base model v2: expected minutes and a long-run variant (2026-11-27)

**Question.**
- Does adding **expected minutes when playing** fix the starter/sub calibration problem from E1/E2?
- Can a **long-run-only** base model (no short scoring-form windows) match the best supervised model? E4's RL agent sits on that model, so the agent is the only part reacting to recent form (M1).

**model_version** (`p2b.<model>.feat-v2`; features `feat-v2` = `feat-v1` + the new columns; every `feat-v1` column is bit-identical to before for 2022-23 → 2025-26):
- `p2b.a_base_rate.feat-v2`: base rate of the fit rows
- `p2b.c_pooled_lr_v1.feat-v2`: Phase 1 model (c), 13 `feat-v1` features, refit here for paired comparisons
- `p2b.v2_short.feat-v2`: (c) + `log_exp_mins` + `log_xg_match` (15 features)
- `p2b.v2_long_b0.feat-v2`: long-run model, 13 features:
  - `xg90_long` and `goals90_long`: last 38 appearances, shrunk with k pseudo-90s of the position prior
  - `start_rate`, `log_exp_mins` (playing time)
  - `log_xg_match_long`
  - `team_att`, `team_att_sot`, `opp_def`, `opp_def_sot`, `home`, `is_fwd`, `log_apps`, `newcomer`
  - **No** 10-app xG/90, 20-app goals/90, 10-row minutes or minutes trend.

**New features** (`scripts/features.py`; all from rows with kickoff < deadline):
- `exp_mins` = (minutes in the last 10 *appearances* + 3 × position prior) / (appearances + 3). Prior = mean minutes per appearance, 2016-17 → 2021-22. Plain words: "when he plays, how long does he usually play?". Unlike `mins_avg`, 0-minute squad rows do not count.
- `log_xg_match` = log λ, where λ = xG/90 × exp_mins/90 × team-attack ratio × opponent-defence ratio. This is the player's expected xG in this match; P(goal) ≈ 1 − e^(−λ).
  - **Caveat:** in a logistic regression, log λ is an exact sum of features that are already in the model (log xG/90, log exp_mins/90, `team_att`, `opp_def`). It can only change the fit through the L2 penalty. The real new information is `log_exp_mins`.
- `xg90_long` / `goals90_long`: last 38 appearances. Raw sums are stored, so the model can re-shrink them with a tuned k.
- **Leakage tests** (`tests/test_leakage.py`, now with a 2026-27 cutoff): the new columns are in the future-perturbation check at 6 deadlines and in the 300-row brute-force recomputation.

**Data / split.** Fit = train (2022-23 GW16+, 2023-24); tune = validation 2024-25. Then:
- refit on train+val → 2025-26, **used as test 3 times** (D12);
- refit on train+val+test → 2026-27 GW1–11, **untouched**.

MID/FWD with minutes > 0 only. One model per horizon.

**Tuning (validation only).** v2_long's k, mean log loss over h=1..3:

| k | 2.5 | **5** | 10 | 20 |
|---|---|---|---|---|
| log loss | 0.33514 | **0.33507** | 0.33527 | 0.33577 |

k = 5 is chosen. That is lighter shrinkage than planned ("heavily shrunk"), but the 38-appearance window already makes the rate slow-moving. Nothing else is tuned.

### Results: Δlog loss ×10⁻³, paired gameweek bootstrap 95% CI (B = 2000), all players

| comparison | season | h=1 | h=2 | h=3 |
|---|---|---|---|---|
| v2_short − base rate | val 2024-25 | −38.20 [−44.74, −31.70] | −37.58 [−44.16, −30.64] | −36.83 [−43.76, −29.93] |
| | 2025-26 (used as test 3 times) | −27.16 [−32.56, −21.32] | −24.58 [−29.67, −19.15] | −25.51 [−30.38, −19.97] |
| | 2026-27 GW1–11 (untouched) | −29.39 [−36.67, −22.74] | −27.61 [−34.31, −21.52] | −26.88 [−34.56, −19.24] |
| Phase 1 (c) v1 − v2_short | val | +0.11 [−0.25, +0.49] | +0.09 [−0.17, +0.33] | +0.13 [−0.19, +0.43] |
| | 2025-26 (×3) | +0.20 [−0.13, +0.54] | +0.14 [−0.15, +0.43] | +0.16 [−0.23, +0.61] |
| | 2026-27 (untouched) | +0.31 [−0.14, +0.75] | +0.39 [−0.05, +0.75] | +0.52 [−0.01, +0.99] |
| v2_long − v2_short | val | −0.69 [−2.82, +1.56] | −0.97 [−3.09, +1.25] | −0.56 [−3.04, +2.08] |
| | 2025-26 (×3) | +0.12 [−1.74, +2.07] | −1.00 [−2.83, +0.95] | −1.15 [−2.99, +0.67] |
| | 2026-27 (untouched) | +1.00 [−3.69, +5.49] | −1.13 [−5.55, +3.27] | +0.10 [−5.20, +4.85] |

n (h=1): 7,009 / 6,775 / 2,022.

### Calibration by role, h=1: mean predicted p vs observed rate

`subs (ex post)` = did not start *this* match; `role_*_exante` = start-rate band known at the deadline (see M2).

| season | model | subs (ex post) | role: mostly sub | mixed | mostly starts |
|---|---|---|---|---|---|
| val | v2_short | 0.095 vs 0.055 | 0.083 vs 0.077 | 0.114 vs 0.098 | 0.189 vs 0.190 |
| val | v2_long | 0.104 vs 0.055 | 0.087 vs 0.077 | 0.120 vs 0.098 | 0.197 vs 0.190 |
| 2025-26 (×3) | v2_short | 0.089 vs 0.052 | 0.077 vs 0.075 | 0.108 vs 0.117 | 0.156 vs 0.155 |
| 2025-26 (×3) | v2_long | 0.095 vs 0.052 | 0.077 vs 0.075 | 0.113 vs 0.117 | 0.158 vs 0.155 |
| 2026-27 (untouched) | v2_short | 0.084 vs 0.043 | 0.075 vs 0.082 | 0.101 vs 0.103 | 0.159 vs 0.166 |
| 2026-27 (untouched) | v2_long | 0.091 vs 0.043 | 0.076 vs 0.082 | 0.103 vs 0.103 | 0.161 vs 0.166 |

Phase 1 (c) on val: subs (ex post) 0.097 vs 0.055. Reliability tables per ex-post role are in `reports/phase2b_val.md` and `reports/phase2b_test.md`.

**Slices, v2_long − v2_short, h=1 (ex post).** v2_long is better on starters and worse on subs:
- starters: val −3.86 [−6.87, −0.93], 2025-26 −1.91 [−4.66, +0.70], 2026-27 −1.31 [−7.69, +5.12]
- subs: val +5.07 [+2.75, +7.52], 2025-26 +3.92 [+1.34, +6.74], 2026-27 +4.93 [+1.09, +8.20]

By ex-ante role on val, v2_long wins on "mostly starts" (−7.11 [−10.83, −3.43]). That did **not** replicate on 2025-26 (+1.13 [−2.66, +5.23]).

**Conclusions.**
1. **Expected minutes add essentially nothing** beyond Phase 1's start rate and squad-row minutes. v2_short ≈ (c) on all three seasons; the differences are a few ×10⁻⁴ and every CI but one touches 0.
2. **The "subs over-predicted" problem was mostly a slicing artefact (M2).** By ex-ante role, all models are within about 1 point of the observed rate, except "mixed" on val (+1.6 points). No base-model feature can close the ex-post gap without knowing the lineup.
3. **The long-run model is as good as the short-form one** overall (CIs span 0 on all three seasons). It is slightly better for starters and worse for subs: recent form seems to matter more for fringe players.
4. **Base for RL (D13): `v2_long`, k = 5.** Best supervised model for comparison (ii): `v2_short`.

---

## E4 — RL agent on the long-run base, with role in the state (2026-11-27; D13)

**Question.** If the base model ignores recent scoring form, can the RL agent supply it?
- **Headline:** does (v) RL frozen on v2_long beat (ii) v2_short? That is learned adaptation vs hand-picked form windows.
- **Secondary:** (v) vs (iv) best fixed α, and (v) vs (iii) v2_long with b = 0.

**Design.** As D9, except (D13):
- `p_base` = v2_long (k = 5), out-of-fold in the training environment;
- state = evidence count × surprise × **role** × `b` bucket. Role = tertiles of shrunk start rate in the training environment (edges 0.31 / 0.68 on train), giving 81 cells.

Evidence, update rule, α set, Brier-improvement reward, per-player-season episodes, timing guards, per-deadline-batch Q step, 50 passes, ε 0.3 → 0.05 and 5 seeds are all unchanged.

**model_version** (`p2b.<model>.feat-v2`):
- `v2_long_fixed_a0.05_w3`
- `v2_long_rl_frozen_s{0..4}`
- `v2_long_rl_online_s{0..4}` (online ε = 0.05)
- plus the E3 models as (i)–(iii)

**Environments.**

| run | training env | evaluation env |
|---|---|---|
| val | 11,200 decisions / 918 player-seasons | 2024-25: 7,173 / 434 |
| 2025-26 (×3) | 18,373 / 1,352 (train+val) | 6,991 / 474 |
| 2026-27 GW1–11 (untouched) | 25,364 / 1,826 (train+val+test) | 2,214 / 379 |

In the 2026-27 run, the agent replays the whole season, and each row is scored once (`reports/phase2b_2627_ledger.json`).

**Tests** (`.venv/bin/python -m pytest tests/ -q` → **23 passed**):
- all earlier tests still pass;
- `tests/test_live_rl.py`:
  - the **live code**, run as if issuing at the 2026-27 GW11 deadline with every later row deleted, reproduces the backtest's p_base and b **exactly** (atol 1e-7, 187 rows);
  - the live code refuses when handed rows from after the deadline;
  - role-state future perturbation: states, actions and `b` before a cutoff are unchanged when later outcomes are scrambled.

### Validation 2024-25 tuning (mean log loss over h=1..3; Δ vs v2_long b=0 ×10⁻³)

Fixed α: every cell is worse than b = 0. The best is α = 0.05, W = 3, at **+0.94**. The full grid is in `reports/phase2b_val.md`.

RL frozen, mean over 5 seeds (sd of seed log loss in brackets, ×10⁻³):

| W \ γ | 0.8 | 0.9 | 0.95 |
|---|---|---|---|
| 3 | **+2.80** (0.79) | +3.36 (1.46) | +2.98 (1.58) |
| 5 | +3.85 (0.98) | +3.30 (2.01) | +3.30 (0.85) |
| 8 | +3.93 (1.44) | +3.54 (1.15) | +4.22 (0.80) |

Frozen at 2026-11-27 14:20:31Z in `reports/phase2b_config.json`:
- k = 5
- fixed α = 0.05, W = 3
- RL W = 3, γ = 0.8
- **live mode = frozen**: at W = 3, γ = 0.8 the 5-seed mean validation log loss was 0.33787 frozen vs 0.33803 online
- live seed = 0, fixed before any test look

**Every RL and fixed-α configuration was worse than b = 0 on validation.**

### Headline: Δlog loss ×10⁻³, all players

RL rows: mean over 5 seeds (range of the seed point estimates; how many seeds' paired 95% CIs lie entirely above 0 / below 0). Positive = the first model is worse.

| comparison | season | h=1 | h=2 | h=3 |
|---|---|---|---|---|
| **(v) RL frozen − (ii) v2_short** | val | +2.26 (+1.26…+3.28; 2/5 above, 0/5 below) | +1.85 (+0.58…+2.79; 1/5, 0/5) | +2.07 (+0.81…+3.17; 1/5, 0/5) |
| | 2025-26 (used as test 3 times) | +2.48 (+1.68…+3.75; 3/5, 0/5) | +1.20 (+0.18…+2.59; 1/5, 0/5) | +0.60 (−0.67…+1.69; 0/5, 0/5) |
| | 2026-27 GW1–11 (untouched) | +1.92 (+0.53…+3.81; 0/5, 0/5) | −1.07 (−2.20…+0.44; 0/5, 0/5) | +0.34 (−0.89…+1.20; 0/5, 0/5) |
| (vi) RL online − (ii) v2_short | val | +2.22 (+1.41…+2.96; 2/5, 0/5) | +2.07 | +2.39 |
| | 2025-26 (×3) | +3.28 (+1.94…+4.63; 3/5, 0/5) | +2.29 | +1.72 |
| | 2026-27 (untouched) | +2.35 (+0.29…+4.71; 0/5, 0/5) | −0.58 | +0.69 |
| (v) RL frozen − (iv) fixed α | val | +1.74 (+0.74…+2.75; 2/5, 0/5) | +1.87 | +1.97 |
| | 2025-26 (×3) | +1.13 (+0.32…+2.40; 0/5, 0/5) | +0.92 | +0.68 |
| | 2026-27 (untouched) | +1.07 (−0.32…+2.96; 1/5, 0/5) | +0.39 | +0.31 |
| (v) RL frozen − (iii) v2_long b=0 | val | +2.95 (+1.94…+3.96; 4/5, 0/5) | +2.82 | +2.63 |
| | 2025-26 (×3) | +2.36 (+1.55…+3.63; 4/5, 0/5) | +2.20 | +1.75 |
| | 2026-27 (untouched) | +0.92 (−0.47…+2.81; 1/5, 0/5) | +0.07 | +0.23 |
| (iv) fixed α − (iii) v2_long b=0 | val | +1.21 [−0.49, +2.92] | +0.94 [−0.75, +2.61] | +0.66 [−0.98, +2.35] |
| | 2025-26 (×3) | +1.23 [−0.03, +2.48] | +1.27 [+0.01, +2.58] | +1.07 [−0.21, +2.30] |
| | 2026-27 (untouched) | −0.15 [−2.29, +2.48] | −0.32 [−2.63, +2.25] | −0.08 [−2.61, +2.57] |

- **Seed spread**, RL frozen vs v2_short (sd of the 5 seed estimates, ×10⁻³, h=1/2/3): val 0.79/0.86/0.84; 2025-26 0.88/1.02/1.13; 2026-27 1.21/1.04/0.84. Per-seed CIs are in the reports.
- **Brier tells the same story.** On 2025-26, h=1, RL frozen − v2_short is a mean of +0.32 ×10⁻³.

### Slices, h=1, RL frozen − (iii) v2_long b=0 (mean over seeds, ×10⁻³)

| season | starters (ex post) | subs (ex post) | newcomers | role: mostly sub | mixed | mostly starts |
|---|---|---|---|---|---|---|
| val | +6.75 | −3.95 | +2.83 | +1.73 | +1.22 | +5.71 |
| 2025-26 (×3) | +6.30 | −5.00 | +2.82 | +2.14 | +2.58 | +2.34 |
| 2026-27 (untouched) | +4.10 | −4.48 | −1.16 | +4.00 | −2.21 | +1.43 |

The ex-post pattern from E2 is back: the offset helps ex-post subs and hurts ex-post starters. By **ex-ante** role, it hurts in 8 of 9 cells. Mean forecast p at h=1 drops by about 1 point under RL; for example, 2025-26 has a seed mean of 0.105 vs v2_long's 0.116 and an observed rate of 0.116. This is M3, the downward-biased evidence.

### Diagnostics

**Action distribution** (share of decisions, frozen policy):
- α = 0: 46–57% on 2025-26 and 33–48% on validation.
- α = 0.4: 3–16% on 2025-26 and 3–13% on validation.
- Online is similar. Tables are in the reports.

**The policy depends on role.** On 2025-26, seed 0 chose α = 0 at 75% of "mostly starts" visits, 53% of "mixed" and 31% of "mostly sub". The visit-weighted mean greedy α (median over seeds) is 0.066 on both val and 2025-26.

**Cell visits.**
- Validation: 80 of 81 cells visited, 46 with ≥ 50 visits; the top 10 cells hold 34% of visits.
- 2025-26: 72 visited, 49 with ≥ 50 visits.
- Per-cell visits, greedy α (seed 0 and median of seeds) and Q-tables are in `reports/phase2b_policy_cells_{val,test}.csv` and `reports/phase2b_policy_{val,test}.json`.
- Heatmaps: `reports/phase2b_policy_{val,test}.png`.

**`b` trajectories for the provisional featured 20** (`reports/phase2b_b_traj_featured_test.{png,csv}`, 2025-26, frozen seed 0 and fixed α):
- 18 of the 20 have decisions.
- 3 never move.
- `b` ranges from −1.03 to +0.56.
- End-of-season examples: Isak −0.43, Garnacho −0.42, Saka +0.22, Haaland −0.01.
- The list is still provisional; it freezes on/after Nov 30 (D6).

**Test-season use (recorded).**
- 2025-26: third use, under D12. `run_phase2b.py final-test --confirm-reuse-test D12`, started 14:20:52Z, finished 14:20:59Z.
- It was logged in `reports/test_season_uses.json` before any label was read. The script now refuses a rerun, and refuses any 4th use without a new decision and a code change.
- 2026-27 GW1–11: first and only scoring, `check-2627 --through-gw 11`, 14:21:50Z → 14:21:59Z.
- The M3 diagnosis was done afterwards, on validation data only. Nothing was changed after seeing either result.

**Conclusions.**
1. **Headline: no.** RL frozen on the long-run base does **not** beat v2_short.
   - It is worse at h=1 on all three seasons: +2.3 on val, +2.5 on 2025-26 (reused) and +1.9 on 2026-27 (untouched) ×10⁻³. Some seeds' CIs exclude 0 on val and 2025-26; none do on 2026-27.
   - On untouched 2026-27 at h=2, the mean is slightly *better* (−1.07), but no seed is significant. That is the only place the result leans the other way, and it is within noise.
2. **The redesign removed the double count (M1) but not the problem.** Fixed α on v2_long is still ≈ +1 worse than b = 0 on val and 2025-26, and ≈ 0 on 2026-27. Recent scoring form, measured this way, carries little signal beyond a long-run rate.
3. **RL ≈ or slightly worse than the best fixed α.** On every season the mean is +1 to +2 ×10⁻³; on 2025-26 and 2026-27 the seed CIs mostly span 0.
   - The agent learned a sensible-looking rule: move subs, leave starters. But it moves too often. One plausible reason, not tested here, is Q-learning's maximisation bias with very noisy rewards: action effects are ~10⁻³, while Brier reward noise is ~10⁻¹.
4. **The offset's systematic downward drift (M3) is the clearest problem found.** It explains the ex-post slice pattern of both E2 and E4.
5. **Online vs frozen:** online is slightly worse on 2025-26 and 2026-27, as in E2.
6. **Live:** per D14 the RL goes live anyway (frozen, seed 0). The evidence above says it will probably be slightly *worse* than the supervised model, by about 0.002 log loss, and will publish slightly lower probabilities on average.

### 2026-27 GW12–13 check (2026-12-05, untouched rows)

`run_phase2b.py check-2627 --through-gw 13`, 2026-12-05 07:35Z. The first and only Phase 2b scoring of GW12–13 (ledger check 2). Both GWs were `data_checked`. The features were rebuilt after the live gap-fill (`live_forecast.py --dry-run`; all 130 fixtures of GW1–13 present). Report: `reports/phase2b_2627_gw12-13.md`. 376 appearances per horizon.

**Caveat:** the bootstrap resamples gameweeks, and there are only 2 here. The CIs are therefore too narrow to mean much. Read the point estimates and seed counts, not the intervals.

| Δlog loss ×10⁻³ (mean over 5 seeds; seed range) | h=1 | h=2 | h=3 |
|---|---|---|---|
| RL frozen vs v2_short (headline) | +1.31 [−1.94, +3.18] | +0.20 [−2.77, +2.28] | +0.40 [−3.54, +3.19] |
| RL frozen vs v2_long b=0 | +2.48 [−0.77, +4.35] | +5.88 [+2.91, +7.96] | +6.14 [+2.20, +8.92] |
| RL frozen vs best fixed α | −3.94 | −1.64 | −0.90 |
| v2_long b=0 vs v2_short (supervised) | −1.17 | −5.68 | −5.74 |

- Same picture as GW1–11. RL frozen is not better than v2_short, and it is worse than its own base (v2_long b=0) at every horizon. At h=2–3 all 5 seeds' CIs are above 0.
- The slices repeat the E4 pattern. Subs are better (−7.2 at h=1) and starters worse (+8.3). The agent moves subs and that pays a little, but starters lose more.
- The live D14 card is seed 0. The card's Q-table equals this run's seed 0 (checked by the script).


---

## E5 — Centred evidence + double Q-learning on v2-long (2026-11-27; D15)

**Question.** E4's RL agent lost to b = 0 by ≈ 3 ×10⁻³ on validation. Two causes were diagnosed: the evidence is biased low (M3), and Q-learning's max over very noisy values makes "move" look better than "don't move" (maximisation bias). Does fixing each one help? The realistic goal, given that fixed α ≈ b = 0, is **"the agent learns to stop acting on noise"**, not "RL beats supervised".

**Design (D15).** Arms on `v2_long` (k = 5):

| arm | evidence | learner |
|---|---|---|
| e4 | raw | Q |
| A | raw | double Q |
| B | centred | Q |
| C | centred | double Q |
| fixed α | raw and centred | none |

- Grid per RL arm: W ∈ {3, 5, 8} × γ ∈ {0.8, 0.9, 0.95} × 5 seeds. Everything else is as D13.
- Centring constants: fixed point (mean `e_c` = 0 per role in the training env; see D15 for the deviation from the brief).
- Selection and live-switch criteria were pre-registered at 16:33:13Z, before the validation run at 16:33:29Z.

**model_version** (`p2c.<name>.feat-v2`): `{arm}_w{W}_g{γ}_{frozen|online}_s{seed}`, `fixed_{raw|centred}_a{α}_w{W}`, plus `v2_short`, `v2_long_b0`, `c_pooled_lr_v1` and `a_base_rate`. Live: `p2c.rl_frozen.v2_long.feat-v2.ev-centred.dq.fit2526`.

**Data / labels.**
- Validation: fit on train (2022-23 GW16+, 2023-24) and evaluate on 2024-25. 11,200 / 7,173 decisions. **2024-25 is also the tuning set, and the chosen config is the best of 3 new arms × 9 configs, so its numbers are optimistic.**
- 2026-27 check: fit on 2022-23 GW16+ … 2025-26, then evaluate 2026-27. 25,364 / 2,214 decisions. Labelled **"2026-27 GW1–11, seen once"**: Phase 2b scored these rows once, and the M3 diagnosis that motivated this phase was made on validation only. Ledger `reports/phase2c_2627_ledger.json`; a rerun is refused. GW12+ is untouched.
- **2025-26 is not scored.**
- Runtimes (M1 8 GB): `val` 124 s (180 RL runs + fixed grid + evaluation, B = 2000), `check-2627` 33 s, `live-card` 7 s, `live_forecast.py --dry-run --verify-model` 19 s.

**Tests** (`.venv/bin/python -m pytest tests/ -q` → **36 passed**; the 23 earlier tests are unchanged):
- `tests/test_rl_phase2c.py` (11 new):
  - **Null world with real xG** (real appearances and xG, v2_long `p_base`, `y ~ Bernoulli(p_base)`). Fit on even player codes, checked on odd: centred mean +0.005 / +0.021 / +0.030 at W = 3/5/8 (|·| < 0.05 ✓). **Canary:** raw −0.199 at W = 3 (< −0.1 ✓).
    - Across seasons (fit 2022-24, check 2024-25): raw −0.255 / −0.197 / −0.163 → centred −0.054 / −0.059 / −0.065. The first version asserted |·| < 0.05 here and failed; it now asserts that more than half the bias is removed (M4).
  - **Double Q, synthetic null world:** α = 0 on **100%** of decisions (Q-learning: 97.1%); reward 0.0 vs −10.5 for fixed α = 0.05.
  - **Double Q, regime-switching world:** α = 0.4 is modal in high-surprise states (76.6%; Q-learning 62.9%) at **94.7%** of the best fixed α's reward (Q-learning 104%). Double Q is more conservative, as expected.
  - Frozen double Q acts on QA + QB, and ties go to α = 0.
  - **Defaults reproduce E4:** the seed-0 Q-table at W3 γ0.8 equals `reports/phase2b_policy_val.json`.
- `tests/test_live_rl.py`: the live code replays the D15 card at the GW11 deadline and reproduces the 2026-27 check's frozen seed-0 `b` exactly (atol 1e-7). The D14 card's test still passes.
- **E4 reproduced inside `val`:** Q-tables (8 dp), every frozen/online prediction (bit-equal to `preds_p2b_val.parquet`) and the whole 5-dp grid in `reports/phase2b_val.md`. `val` refuses to select if any of these differ.

### Evidence diagnostics (b = 0; full table in `reports/phase2c_val.md`, `phase2c_evidence_val.csv`)

| W | training raw | training centred | val raw (clip −/+) | val centred (clip −/+) |
|---|---|---|---|---|
| 3 | −0.245 | 0.000 | **−0.334** (0.2% / 9.2%) | −0.084 (0% / 11.4%) |
| 5 | −0.173 | 0.000 | −0.278 (0.0% / 5.6%) | −0.101 (0% / 7.0%) |
| 8 | −0.130 | 0.000 | −0.258 (0% / 2.4%) | −0.125 (0% / 2.7%) |

- Centring constants (W = 3, train env): mostly sub −0.518, mixed −0.203, mostly starts −0.170. The bias is largest for subs.
- On validation the centred evidence is still low, at −0.08 to −0.12. This is the season shift seen in the null-world test.

### Validation tuning: best (W, γ) per arm, 5-seed mean log loss over h=1..3 (Δ vs v2_long b=0 ×10⁻³)

| arm | best W, γ | frozen | online | α = 0 share (frozen) | mean b (frozen) |
|---|---|---|---|---|---|
| e4 (raw, Q) | 3, 0.8 | 0.33787 (+2.80) | 0.33803 (+2.96) | 41% | −0.194 |
| A (raw, double Q) | 8, 0.9 | 0.33520 (+0.13) | 0.33621 (+1.14) | 91% | −0.024 |
| B (centred, Q) | 3, 0.8 | 0.33638 (+1.31) | 0.33691 (+1.84) | 36% | −0.142 |
| **C (centred, double Q)** | **8, 0.95** | **0.33509 (+0.02)** | 0.33611 (+1.04) | **98%** | **−0.003** |
| fixed α raw | α 0.05, W 3 | 0.33600 (+0.94) | | | −0.136 |
| fixed α centred | α 0.05, W 3 | 0.33656 (+1.49) | | | −0.029 |

- **Every** A and C cell (18) beats every e4 cell; for example, the worst C cell is 0.33665 against the best e4 cell's 0.33787.
- Seed sd at the chosen config is 0.04 ×10⁻³, against 0.79 for e4.
- Full grid: `reports/phase2c_val_grid.csv`.

**Selection and criteria (pre-registered):** arm C, W = 8, γ = 0.95, frozen.
1. 0.33509 < 0.337865 ✓
2. mean b −0.0029 ✓
3. mean p (h=1) 0.13511 vs 0.13535 ✓

**All met.**

### Headline: Δlog loss ×10⁻³, all players (mean over 5 seeds; seed range; seeds whose paired 95% CI is below / above 0)

| comparison | season | h=1 | h=2 | h=3 |
|---|---|---|---|---|
| **C chosen − current live (E4 seed 0)** | val (tuning set) | −2.64 (−2.67…−2.55; 5/5 below) | −3.09 (5/5 below) | −2.69 (5/5 below) |
| | 2026-27 GW1–11, seen once | **+0.64** (+0.44…+0.84; 0/5, 0/5) | **+1.32** (0/5, 0/5) | **+1.23** (0/5, 0/5) |
| C chosen − (iii) v2_long b=0 | val | +0.03 (+0.00…+0.12; 0/5, 0/5) | +0.03 | +0.02 |
| | 2026-27, seen once | +0.16 (−0.03…+0.37; 0/5, 0/5) | +0.25 (0/5, 1/5 above) | +0.24 (0/5, 1/5 above) |
| C chosen − (ii) v2_short | val | −0.65 (0/5, 0/5) | −0.94 | −0.55 |
| | 2026-27, seen once | +1.17 (0/5, 0/5) | −0.89 | +0.34 |
| C chosen − best fixed α (centred) | val | −1.58 (4/5 below) | −1.49 (4/5 below) | −1.34 |
| | 2026-27, seen once | +0.59 (0/5, 0/5) | +0.75 | +0.52 |

Each arm's frozen best minus v2_long b=0, h=1 (seed mean):

| arm | val | 2026-27 GW1–11, seen once |
|---|---|---|
| e4 | +2.95 | +0.92 |
| A | +0.19 | +0.34 |
| B | +1.11 | +0.39 |
| C | +0.03 | +0.16 |
| fixed centred | +1.61 [+0.06, +3.07] | −0.42 [−2.51, +2.03] |
| fixed raw | +1.21 | −0.15 |

- **Why C looks worse than the live model on 2026-27 but better than the e4 arm:** the live model is E4's **seed 0**, and on 2026-27 that seed happened to be E4's best (≈ −0.47 vs b = 0 at h=1; the E4 seed mean was +0.92, range −0.47…+2.81). Against the e4 *seed mean*, C is ≈ −0.8 better at h=1. Against the actual live seed it is +0.6 worse. No seed's CI excludes 0 either way.
- **Seed spread** (sd of seed point estimates, vs b=0, h=1): C 0.05 (val) / 0.17 (2026-27); e4 0.79 / 1.21. Double Q mostly removed the seed lottery.

### Slices, h=1, frozen, Δ vs v2_long b=0 ×10⁻³ (seed mean)

| season | arm | starters (ex post) | subs (ex post) | role: mostly sub | mixed | mostly starts |
|---|---|---|---|---|---|---|
| val | C | +0.11 | −0.11 | −0.01 | +0.06 | +0.05 |
| val | e4 | +6.75 | −3.95 | +1.73 | +1.22 | +5.71 |
| val | B | +3.68 | −3.55 | −0.51 | −0.10 | +3.79 |
| 2026-27, seen once | C | +0.50 | −0.40 | +0.15 | −0.10 | +0.54 |
| 2026-27, seen once | e4 | +4.10 | −4.48 | +4.00 | −2.21 | +1.43 |

The E2/E4 pattern (helps ex-post subs, hurts ex-post starters) is essentially gone under C, because C hardly moves `b`.

### Diagnostics

**Action distribution by role** (state role bucket, frozen, mean over 5 seeds, validation; share of α = 0):

| arm | mostly sub | mixed | mostly starts | α = 0.4 share |
|---|---|---|---|---|
| e4 | 37% | 40% | 46% | 9.2% |
| A | 94% | 91% | 88% | 0.7% |
| B | 28% | 33% | 46% | 10.0% |
| C | 99.7% | 95% | 99.8% | 0.0% |

C's only real moves are in the "mixed" role: mean α there is 0.003, against 0.000 for the other roles. Online C moves more (α = 0 on 85%) and is worse (+1.04 on val), as in E2/E4.

**Mean b and mean p, h=1:**

| model | val mean p | 2026-27 mean p |
|---|---|---|
| C | 0.1351 | 0.1097 |
| e4 | 0.1226 | 0.1043 |
| v2_long b=0 | 0.1353 | 0.1104 |
| v2_short | 0.1297 | 0.1086 |
| observed rate | 0.1228 | 0.1137 |

- Mean b (val, frozen, seed mean): C −0.003 (6% of rows b ≠ 0), e4 −0.194 (86%), B −0.142, A −0.024.
- Live dry run at the GW12 deadline: mean b −0.0049, 10.8% of rows b ≠ 0 (live E4: −0.155, 79%).

**Policy:** Q-tables (QA, QB per seed), greedy α and visits for the best config of every arm are in `reports/phase2c_policy_val.json`; the heatmap is `reports/phase2c_policy_val.png`.

**Conclusions.**
1. **Double Q-learning fixed most of what was wrong with the agent.** With noisy rewards (SNR ≈ 1:100), plain Q-learning's max over noisy values made moving look profitable. Double Q's agents learned to stay put (α = 0 on 88–100% of decisions) and fell from +2.8 to +0.0–0.2 ×10⁻³ vs b = 0 on val. Seed noise fell by an order of magnitude.
2. **Centring the evidence (the M3 fix) helped less than expected,** and only partly removes the bias out of sample (val mean −0.08 to −0.12 instead of −0.26 to −0.33). With plain Q it still lost +1.3 to b = 0 on val. M4 records the corrected diagnosis.
3. **The agent "learned to stop acting on noise", and that is all.** C ≈ v2_long b = 0 on both seasons: +0.03 on val, +0.16 on 2026-27 at h=1, CIs spanning 0. There is still no evidence that recent form, measured this way, adds signal beyond the long-run base. RL does not beat supervised: C vs v2_short is −0.65 on val and +1.17 on 2026-27 at h=1, both within noise.
4. **Pre-registered criteria were met on validation, so per the user's decision C replaces the live card,** pending the user's OK to commit and push. The 2026-27 "seen once" result does not support "better than the current live model". It is +0.6 to +1.3 worse than E4 seed 0, within noise, because that seed got lucky. What the switch does buy: live forecasts stop drifting about 1 point low (mean b −0.005 instead of −0.155), and seed luck stops deciding the published numbers.
5. **Next honest test:** GW12+ of 2026-27 is untouched. `run_phase2c.py check-2627 --through-gw 12` scores it once, when GW12 is `data_checked`.

### 2026-27 GW12–13 check (2026-12-05, untouched rows)

`run_phase2c.py check-2627 --through-gw 13`, started 07:35:49Z, finished 07:36:17Z. The first and only Phase 2c scoring of GW12–13 (ledger check 2). The data is as in E4's GW12–13 check. Report: `reports/phase2c_2627_gw12-13.md`. Same caveat: only 2 gameweeks, so the CIs are too narrow to trust.

| Δlog loss ×10⁻³, chosen C (W=8, γ=0.95, frozen; 5-seed mean, seed range) | h=1 | h=2 | h=3 |
|---|---|---|---|
| vs v2_long b=0 | −0.58 [−1.56, −0.10] | −0.26 [−0.87, +0.30] | −0.00 [−0.40, +0.64] |
| vs v2_short | −1.75 | −5.94 | −5.74 |
| vs D14 live (E4 seed 0) | −4.93 | −8.22 | −8.93 |
| vs best fixed α (centred) | −6.17 | −6.81 | −6.09 |

- On untouched data, C ≈ v2_long b=0 again (within ±0.6 ×10⁻³). It is clearly better than the old live card, E4 seed 0, at every horizon. That is the opposite of GW1–11 (seen once), where E4 seed 0 had been lucky. The D15 switch was right on fresh data, for the reason E5 gave: C barely moves b.
- Arms A, B and e4 are all worse than b=0 (+1.2 to +6.1 at h=1–3). Online C is +0.7 to +1.0 worse than b=0 (frozen C is −0.6 to 0.0).
- Chosen config, seed 0, scored rows: mean b −0.0073; b ≠ 0 on 14.3% of rows. The live card's Q equals this run's seed 0.
- The beat over v2_short comes from the long-run base (v2_long b=0 vs v2_short: −1.2 / −5.7 / −5.7), not from RL.

### Featured-20 slice (frozen list, 2026-12-05)

`scripts/report_featured.py` re-slices the already-scored predictions (GW1–11 from the first check, GW12–13 from the second) on the frozen featured 20 (`data/featured/featured20.csv`, D6). Nothing is refit or newly scored. Outputs: `reports/featured20_2627.md`, `featured20_2627_metrics.csv`, `featured20_2627_players.csv`, `featured20_2627_players.png`, `featured20_2627_reliability.png`.

GW1–13 combined (13 gameweeks), h=1:

| slice | n | observed rate | mean p, live C | C vs v2_long b=0 | v2_short vs v2_long b=0 | base rate vs v2_long b=0 |
|---|---|---|---|---|---|---|
| all MID/FWD | 2,398 | 0.113 | 0.110 | −0.09 [−0.20, −0.00] | −0.66 [−4.46, +3.46] | +28.2 |
| featured 20 | 213 | 0.230 | 0.178 | −0.08 [−0.71, +0.59] | +11.1 [−1.0, +25.1] | +68.4 |

- **The model under-predicts the featured 20:** 49 scoring games against 37.9 expected (sum of p) at h=1. The calibration plot shows the featured points sitting above the diagonal in most bins, and the CIs are wide.
  - A plausible reason, not tested: popularity is not random. Players who are scoring get more pageviews (Haaland 9 vs 5.7 expected, Isak 6 vs 3.9), and the Aug 1 – Nov 29 window overlaps the evaluation window. So selecting on popularity partly selects on outcomes after the fact.
  - The site should say this plainly: the featured slice is an easy-to-read sample, not a fair test.
- Across all players the live configuration is well calibrated (observed 0.113 vs mean p 0.110 at h=1).
- On the featured slice, v2_long beats v2_short by more than on all players (+11 at h=1, +16 at h=2). Long-run quality matters most for the best players.
