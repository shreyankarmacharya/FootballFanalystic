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
