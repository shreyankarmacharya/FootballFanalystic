# Phase 2b test — 2025-26, used as test 3 times (D12) — started 2026-11-27T14:20:52Z, finished 2026-11-27T14:20:59Z

**Label: this season was already used as a test by Phase 1 and Phase 2, and the Phase 2b design was motivated by those results. Treat these numbers as optimistic.** Configuration read from `reports/phase2b_config.json`; everything refit on train+val. Nothing is tuned on these numbers.

Fit seasons: 2022-23, 2023-24, 2024-25 (rows per h: {1: 18167, 2: 17804, 3: 17450}). Evaluate: 2025-26 (REUSED: used as test 3 times, D12; scores may be optimistic).
Config (frozen on validation at 2026-11-27T14:20:31Z): v2_long k_long=5; fixed α=0.05, W=3; RL W=3, γ=0.8; 50 passes, ε 0.3→0.05, step 0.05 per deadline batch, seeds [0, 1, 2, 3, 4]; online ε=0.05. State: count × surprise × role × b.
Training env: 18,373 decisions in 1,352 player-seasons. Eval env: 6,991 decisions in 474 player-seasons.

## Model versions

- `a_base_rate` → `p2b.a_base_rate.feat-v2`
- `c_pooled_lr_v1` → `p2b.c_pooled_lr_v1.feat-v2`
- `v2_short` → `p2b.v2_short.feat-v2`
- `v2_long_b0` → `p2b.v2_long_b0.feat-v2`
- `v2_long_fixed_a0.05_w3` → `p2b.v2_long_fixed_a0.05_w3.feat-v2`
- `v2_long_rl_frozen_s0` → `p2b.v2_long_rl_frozen_s0.feat-v2`
- `v2_long_rl_online_s0` → `p2b.v2_long_rl_online_s0.feat-v2`
- `v2_long_rl_frozen_s1` → `p2b.v2_long_rl_frozen_s1.feat-v2`
- `v2_long_rl_online_s1` → `p2b.v2_long_rl_online_s1.feat-v2`
- `v2_long_rl_frozen_s2` → `p2b.v2_long_rl_frozen_s2.feat-v2`
- `v2_long_rl_online_s2` → `p2b.v2_long_rl_online_s2.feat-v2`
- `v2_long_rl_frozen_s3` → `p2b.v2_long_rl_frozen_s3.feat-v2`
- `v2_long_rl_online_s3` → `p2b.v2_long_rl_online_s3.feat-v2`
- `v2_long_rl_frozen_s4` → `p2b.v2_long_rl_frozen_s4.feat-v2`
- `v2_long_rl_online_s4` → `p2b.v2_long_rl_online_s4.feat-v2`

## E3 — base models

Log loss (Δ vs base rate ×1000 [95% CI])

|                       | all                           | starters                      | subs                          | newcomers                     |
|:----------------------|:------------------------------|:------------------------------|:------------------------------|:------------------------------|
| (1, 'a_base_rate')    | 0.3589 (+0.0 [+0.0, +0.0])    | 0.4247 (+0.0 [+0.0, +0.0])    | 0.2359 (+0.0 [+0.0, +0.0])    | 0.3591 (+0.0 [+0.0, +0.0])    |
| (1, 'c_pooled_lr_v1') | 0.3319 (-27.0 [-32.3, -21.0]) | 0.3998 (-24.9 [-31.9, -17.1]) | 0.2050 (-30.8 [-36.5, -25.1]) | 0.3368 (-22.2 [-34.5, -9.5])  |
| (1, 'v2_long_b0')     | 0.3318 (-27.0 [-32.4, -20.8]) | 0.3977 (-27.0 [-34.1, -19.0]) | 0.2088 (-27.1 [-33.3, -20.2]) | 0.3365 (-22.5 [-33.7, -10.4]) |
| (1, 'v2_short')       | 0.3317 (-27.2 [-32.6, -21.3]) | 0.3996 (-25.1 [-32.0, -17.3]) | 0.2049 (-31.0 [-36.5, -25.2]) | 0.3366 (-22.4 [-34.3, -10.0]) |
| (2, 'a_base_rate')    | 0.3597 (+0.0 [+0.0, +0.0])    | 0.4266 (+0.0 [+0.0, +0.0])    | 0.2346 (+0.0 [+0.0, +0.0])    | 0.3559 (+0.0 [+0.0, +0.0])    |
| (2, 'c_pooled_lr_v1') | 0.3352 (-24.4 [-29.6, -18.9]) | 0.4045 (-22.1 [-30.0, -14.6]) | 0.2058 (-28.8 [-34.2, -23.6]) | 0.3346 (-21.3 [-32.7, -8.7])  |
| (2, 'v2_long_b0')     | 0.3341 (-25.6 [-30.9, -19.9]) | 0.4014 (-25.2 [-32.6, -17.7]) | 0.2084 (-26.2 [-32.6, -19.6]) | 0.3344 (-21.5 [-32.9, -9.1])  |
| (2, 'v2_short')       | 0.3351 (-24.6 [-29.7, -19.2]) | 0.4044 (-22.2 [-30.0, -14.7]) | 0.2056 (-29.0 [-34.4, -23.9]) | 0.3347 (-21.2 [-32.5, -8.7])  |
| (3, 'a_base_rate')    | 0.3591 (+0.0 [+0.0, +0.0])    | 0.4258 (+0.0 [+0.0, +0.0])    | 0.2347 (+0.0 [+0.0, +0.0])    | 0.3571 (+0.0 [+0.0, +0.0])    |
| (3, 'c_pooled_lr_v1') | 0.3338 (-25.3 [-30.4, -19.8]) | 0.4013 (-24.5 [-31.7, -17.5]) | 0.2078 (-27.0 [-32.4, -21.2]) | 0.3365 (-20.5 [-31.8, -8.8])  |
| (3, 'v2_long_b0')     | 0.3325 (-26.7 [-31.4, -21.3]) | 0.3984 (-27.3 [-34.0, -20.8]) | 0.2094 (-25.4 [-32.1, -18.1]) | 0.3362 (-20.9 [-31.6, -9.7])  |
| (3, 'v2_short')       | 0.3336 (-25.5 [-30.4, -20.0]) | 0.4013 (-24.4 [-31.6, -17.3]) | 0.2072 (-27.5 [-33.0, -21.7]) | 0.3367 (-20.4 [-31.7, -8.7])  |

Paired Δlog loss vs v2_short ×1000 [95% CI] (negative = better than v2_short)

|                       | all                     | starters                | subs                    | newcomers               |
|:----------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | +27.16 [+21.32, +32.56] | +25.12 [+17.32, +32.02] | +30.97 [+25.20, +36.51] | +22.44 [+10.03, +34.31] |
| (1, 'c_pooled_lr_v1') | +0.20 [-0.13, +0.54]    | +0.22 [-0.22, +0.73]    | +0.15 [-0.39, +0.68]    | +0.19 [-0.68, +1.11]    |
| (1, 'v2_long_b0')     | +0.12 [-1.74, +2.07]    | -1.91 [-4.66, +0.70]    | +3.92 [+1.34, +6.74]    | -0.10 [-3.10, +2.73]    |
| (2, 'a_base_rate')    | +24.58 [+19.15, +29.67] | +22.23 [+14.72, +30.04] | +28.96 [+23.88, +34.39] | +21.17 [+8.65, +32.48]  |
| (2, 'c_pooled_lr_v1') | +0.14 [-0.15, +0.43]    | +0.11 [-0.32, +0.53]    | +0.20 [-0.27, +0.65]    | -0.09 [-0.77, +0.58]    |
| (2, 'v2_long_b0')     | -1.00 [-2.83, +0.95]    | -3.00 [-5.68, -0.36]    | +2.74 [+0.16, +5.54]    | -0.34 [-3.04, +1.99]    |
| (3, 'a_base_rate')    | +25.51 [+19.97, +30.38] | +24.44 [+17.33, +31.58] | +27.49 [+21.73, +32.98] | +20.40 [+8.72, +31.65]  |
| (3, 'c_pooled_lr_v1') | +0.16 [-0.23, +0.61]    | -0.04 [-0.63, +0.54]    | +0.53 [-0.12, +1.14]    | -0.14 [-1.12, +0.81]    |
| (3, 'v2_long_b0')     | -1.15 [-2.99, +0.67]    | -2.90 [-5.64, -0.25]    | +2.13 [-0.48, +4.75]    | -0.48 [-3.28, +2.10]    |

Calibration by role: mean predicted p vs observed rate. `starters`/`subs` = did he start THIS match (ex post, unknowable at the deadline); `role_*_exante` = start-rate band known at the deadline (< 0.33 / middle / > 0.67)

|                       | starters                | subs                    | role_sub_exante         | role_mixed_exante       | role_start_exante       |
|:----------------------|:------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | 0.127 vs 0.150 (n=4412) | 0.127 vs 0.052 (n=2363) | 0.127 vs 0.075 (n=2228) | 0.127 vs 0.117 (n=2308) | 0.127 vs 0.155 (n=2239) |
| (1, 'c_pooled_lr_v1') | 0.127 vs 0.150 (n=4412) | 0.090 vs 0.052 (n=2363) | 0.077 vs 0.075 (n=2228) | 0.108 vs 0.117 (n=2308) | 0.157 vs 0.155 (n=2239) |
| (1, 'v2_long_b0')     | 0.127 vs 0.150 (n=4412) | 0.095 vs 0.052 (n=2363) | 0.077 vs 0.075 (n=2228) | 0.113 vs 0.117 (n=2308) | 0.158 vs 0.155 (n=2239) |
| (1, 'v2_short')       | 0.127 vs 0.150 (n=4412) | 0.089 vs 0.052 (n=2363) | 0.077 vs 0.075 (n=2228) | 0.108 vs 0.117 (n=2308) | 0.156 vs 0.155 (n=2239) |
| (2, 'a_base_rate')    | 0.127 vs 0.151 (n=4296) | 0.127 vs 0.051 (n=2300) | 0.127 vs 0.076 (n=2239) | 0.127 vs 0.120 (n=2217) | 0.127 vs 0.155 (n=2140) |
| (2, 'c_pooled_lr_v1') | 0.126 vs 0.151 (n=4296) | 0.094 vs 0.051 (n=2300) | 0.079 vs 0.076 (n=2239) | 0.109 vs 0.120 (n=2217) | 0.159 vs 0.155 (n=2140) |
| (2, 'v2_long_b0')     | 0.127 vs 0.151 (n=4296) | 0.098 vs 0.051 (n=2300) | 0.079 vs 0.076 (n=2239) | 0.115 vs 0.120 (n=2217) | 0.159 vs 0.155 (n=2140) |
| (2, 'v2_short')       | 0.126 vs 0.151 (n=4296) | 0.093 vs 0.051 (n=2300) | 0.079 vs 0.076 (n=2239) | 0.109 vs 0.120 (n=2217) | 0.158 vs 0.155 (n=2140) |
| (3, 'a_base_rate')    | 0.127 vs 0.150 (n=4176) | 0.127 vs 0.051 (n=2237) | 0.127 vs 0.079 (n=2229) | 0.127 vs 0.116 (n=2148) | 0.127 vs 0.156 (n=2036) |
| (3, 'c_pooled_lr_v1') | 0.125 vs 0.150 (n=4176) | 0.097 vs 0.051 (n=2237) | 0.081 vs 0.079 (n=2229) | 0.110 vs 0.116 (n=2148) | 0.158 vs 0.156 (n=2036) |
| (3, 'v2_long_b0')     | 0.126 vs 0.150 (n=4176) | 0.101 vs 0.051 (n=2237) | 0.081 vs 0.079 (n=2229) | 0.116 vs 0.116 (n=2148) | 0.158 vs 0.156 (n=2036) |
| (3, 'v2_short')       | 0.125 vs 0.150 (n=4176) | 0.096 vs 0.051 (n=2237) | 0.080 vs 0.079 (n=2229) | 0.111 vs 0.116 (n=2148) | 0.157 vs 0.156 (n=2036) |

Paired Δlog loss vs v2_short ×1000 by ex-ante role

|                       | role_sub_exante         | role_mixed_exante       | role_start_exante       |
|:----------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | +24.97 [+16.33, +33.68] | +23.24 [+14.80, +31.56] | +33.37 [+21.47, +44.94] |
| (1, 'c_pooled_lr_v1') | +0.04 [-0.86, +0.99]    | +0.27 [-0.22, +0.79]    | +0.27 [+0.01, +0.56]    |
| (1, 'v2_long_b0')     | -0.21 [-3.18, +2.58]    | -0.52 [-5.02, +4.14]    | +1.13 [-2.66, +5.23]    |
| (2, 'a_base_rate')    | +21.13 [+11.83, +30.20] | +23.72 [+15.85, +31.66] | +29.07 [+16.24, +40.48] |
| (2, 'c_pooled_lr_v1') | +0.18 [-0.63, +0.97]    | +0.21 [-0.18, +0.65]    | +0.02 [-0.17, +0.21]    |
| (2, 'v2_long_b0')     | -0.32 [-2.99, +2.40]    | -2.58 [-6.93, +1.66]    | -0.07 [-4.36, +4.55]    |
| (3, 'a_base_rate')    | +20.95 [+11.75, +30.14] | +22.74 [+15.00, +30.77] | +33.42 [+21.94, +44.97] |
| (3, 'c_pooled_lr_v1') | -0.00 [-1.04, +1.14]    | +0.50 [-0.03, +1.02]    | -0.02 [-0.23, +0.21]    |
| (3, 'v2_long_b0')     | +1.19 [-1.88, +4.25]    | -2.70 [-6.29, +0.90]    | -2.06 [-5.96, +1.78]    |

Reliability, h=1, v2_short, starters

| bin       |    n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|-----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 |  759 |    0.038 |      0.055 |    0.041 |    0.074 |
| 0.05–0.10 | 1422 |    0.074 |      0.096 |    0.082 |    0.113 |
| 0.10–0.15 |  842 |    0.122 |      0.146 |    0.124 |    0.172 |
| 0.15–0.20 |  568 |    0.172 |      0.21  |    0.178 |    0.245 |
| 0.20–0.30 |  599 |    0.242 |      0.274 |    0.24  |    0.311 |
| 0.30–0.40 |  166 |    0.338 |      0.307 |    0.242 |    0.381 |
| 0.40–0.60 |   56 |    0.453 |      0.446 |    0.324 |    0.576 |
| 0.60–1.00 |    0 |  nan     |    nan     |  nan     |  nan     |

Reliability, h=1, v2_short, subs

| bin       |   n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 | 783 |    0.037 |      0.022 |    0.014 |    0.034 |
| 0.05–0.10 | 846 |    0.073 |      0.047 |    0.035 |    0.064 |
| 0.10–0.15 | 391 |    0.12  |      0.061 |    0.042 |    0.09  |
| 0.15–0.20 | 187 |    0.173 |      0.112 |    0.075 |    0.166 |
| 0.20–0.30 | 133 |    0.237 |      0.128 |    0.081 |    0.195 |
| 0.30–0.40 |  20 |    0.333 |      0.15  |    0.052 |    0.36  |
| 0.40–0.60 |   3 |    0.443 |      0.333 |    0.061 |    0.792 |
| 0.60–1.00 |   0 |  nan     |    nan     |  nan     |  nan     |

Reliability, h=1, v2_long, starters

| bin       |    n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|-----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 |  875 |    0.034 |      0.058 |    0.045 |    0.076 |
| 0.05–0.10 | 1284 |    0.073 |      0.092 |    0.077 |    0.109 |
| 0.10–0.15 |  823 |    0.124 |      0.142 |    0.12  |    0.168 |
| 0.15–0.20 |  565 |    0.174 |      0.227 |    0.194 |    0.263 |
| 0.20–0.30 |  639 |    0.241 |      0.269 |    0.236 |    0.305 |
| 0.30–0.40 |  167 |    0.338 |      0.281 |    0.219 |    0.354 |
| 0.40–0.60 |   59 |    0.449 |      0.475 |    0.353 |    0.6   |
| 0.60–1.00 |    0 |  nan     |    nan     |  nan     |  nan     |

Reliability, h=1, v2_long, subs

| bin       |   n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 | 728 |    0.035 |      0.027 |    0.018 |    0.042 |
| 0.05–0.10 | 802 |    0.073 |      0.037 |    0.026 |    0.053 |
| 0.10–0.15 | 416 |    0.123 |      0.053 |    0.035 |    0.079 |
| 0.15–0.20 | 213 |    0.173 |      0.127 |    0.089 |    0.178 |
| 0.20–0.30 | 167 |    0.237 |      0.12  |    0.079 |    0.178 |
| 0.30–0.40 |  34 |    0.329 |      0.088 |    0.03  |    0.23  |
| 0.40–0.60 |   3 |    0.448 |      0.333 |    0.061 |    0.792 |
| 0.60–1.00 |   0 |  nan     |    nan     |  nan     |  nan     |

## E4 comparisons — 2025-26 (REUSED: used as test 3 times, D12; scores may be optimistic)

Δ = model − reference; negative = the model is better. RL rows: mean over 5 seeds, range of the seed point estimates, and how many seeds' paired 95% CIs lie entirely below / above 0.

| comparison                                 |   h | slice             |   n_rows | Δlog loss ×1000 [95% CI]                               | ΔBrier ×1000 [95% CI]    |
|:-------------------------------------------|----:|:------------------|---------:|:-------------------------------------------------------|:-------------------------|
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | all               |     6775 | mean +2.48; seeds [+1.68, +3.75]; CI<0: 0/5, CI>0: 3/5 | mean +0.316              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | newcomers         |     1485 | mean +2.73; seeds [+0.73, +4.86]; CI<0: 0/5, CI>0: 0/5 | mean +0.520              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_mixed_exante |     2308 | mean +2.06; seeds [-0.03, +3.93]; CI<0: 0/5, CI>0: 0/5 | mean +0.599              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_start_exante |     2239 | mean +3.48; seeds [+2.09, +5.20]; CI<0: 0/5, CI>0: 1/5 | mean +0.315              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_sub_exante   |     2228 | mean +1.92; seeds [+0.50, +3.30]; CI<0: 0/5, CI>0: 0/5 | mean +0.024              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | starters          |     4412 | mean +4.39; seeds [+3.03, +6.26]; CI<0: 0/5, CI>0: 3/5 | mean +0.494              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | subs              |     2363 | mean -1.07; seeds [-2.76, -0.16]; CI<0: 0/5, CI>0: 0/5 | mean -0.015              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | all               |     6596 | mean +1.20; seeds [+0.18, +2.59]; CI<0: 0/5, CI>0: 1/5 | mean +0.051              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | newcomers         |     1454 | mean +2.92; seeds [+0.37, +5.96]; CI<0: 0/5, CI>0: 2/5 | mean +0.478              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_mixed_exante |     2217 | mean +0.46; seeds [-1.72, +1.73]; CI<0: 0/5, CI>0: 0/5 | mean +0.199              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_start_exante |     2140 | mean +2.43; seeds [+0.95, +4.80]; CI<0: 0/5, CI>0: 0/5 | mean +0.158              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_sub_exante   |     2239 | mean +0.75; seeds [-1.25, +1.71]; CI<0: 0/5, CI>0: 0/5 | mean -0.198              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | starters          |     4296 | mean +3.53; seeds [+1.53, +5.57]; CI<0: 0/5, CI>0: 3/5 | mean +0.356              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | subs              |     2300 | mean -3.16; seeds [-4.86, -2.34]; CI<0: 1/5, CI>0: 0/5 | mean -0.518              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | all               |     6413 | mean +0.60; seeds [-0.67, +1.69]; CI<0: 0/5, CI>0: 0/5 | mean -0.104              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | newcomers         |     1420 | mean +2.65; seeds [+0.24, +5.13]; CI<0: 0/5, CI>0: 1/5 | mean +0.351              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_mixed_exante |     2148 | mean +0.35; seeds [-1.99, +2.55]; CI<0: 0/5, CI>0: 0/5 | mean -0.000              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_start_exante |     2036 | mean -0.55; seeds [-2.10, +2.46]; CI<0: 0/5, CI>0: 0/5 | mean -0.382              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_sub_exante   |     2229 | mean +1.90; seeds [+0.18, +3.70]; CI<0: 0/5, CI>0: 0/5 | mean +0.051              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | starters          |     4176 | mean +3.03; seeds [+0.68, +5.45]; CI<0: 0/5, CI>0: 2/5 | mean +0.220              |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | subs              |     2237 | mean -3.92; seeds [-5.44, -3.17]; CI<0: 2/5, CI>0: 0/5 | mean -0.708              |
| (vi) RL online vs (ii) v2_short            |   1 | all               |     6775 | mean +3.28; seeds [+1.94, +4.63]; CI<0: 0/5, CI>0: 3/5 | mean +0.523              |
| (vi) RL online vs (ii) v2_short            |   1 | newcomers         |     1485 | mean +4.40; seeds [+1.88, +7.01]; CI<0: 0/5, CI>0: 3/5 | mean +0.964              |
| (vi) RL online vs (ii) v2_short            |   1 | role_mixed_exante |     2308 | mean +3.59; seeds [+0.76, +6.65]; CI<0: 0/5, CI>0: 2/5 | mean +0.870              |
| (vi) RL online vs (ii) v2_short            |   1 | role_start_exante |     2239 | mean +3.97; seeds [+2.69, +4.69]; CI<0: 0/5, CI>0: 1/5 | mean +0.537              |
| (vi) RL online vs (ii) v2_short            |   1 | role_sub_exante   |     2228 | mean +2.26; seeds [+0.82, +3.70]; CI<0: 0/5, CI>0: 0/5 | mean +0.151              |
| (vi) RL online vs (ii) v2_short            |   1 | starters          |     4412 | mean +5.62; seeds [+3.56, +7.61]; CI<0: 0/5, CI>0: 5/5 | mean +0.776              |
| (vi) RL online vs (ii) v2_short            |   1 | subs              |     2363 | mean -1.10; seeds [-1.98, -0.01]; CI<0: 0/5, CI>0: 0/5 | mean +0.052              |
| (vi) RL online vs (ii) v2_short            |   2 | all               |     6596 | mean +2.29; seeds [+0.81, +3.63]; CI<0: 0/5, CI>0: 2/5 | mean +0.330              |
| (vi) RL online vs (ii) v2_short            |   2 | newcomers         |     1454 | mean +4.89; seeds [+2.16, +8.45]; CI<0: 0/5, CI>0: 4/5 | mean +0.980              |
| (vi) RL online vs (ii) v2_short            |   2 | role_mixed_exante |     2217 | mean +2.46; seeds [-0.35, +5.16]; CI<0: 0/5, CI>0: 0/5 | mean +0.647              |
| (vi) RL online vs (ii) v2_short            |   2 | role_start_exante |     2140 | mean +3.02; seeds [+1.79, +4.39]; CI<0: 0/5, CI>0: 0/5 | mean +0.378              |
| (vi) RL online vs (ii) v2_short            |   2 | role_sub_exante   |     2239 | mean +1.42; seeds [-0.68, +2.89]; CI<0: 0/5, CI>0: 0/5 | mean -0.029              |
| (vi) RL online vs (ii) v2_short            |   2 | starters          |     4296 | mean +5.01; seeds [+2.46, +6.79]; CI<0: 0/5, CI>0: 4/5 | mean +0.692              |
| (vi) RL online vs (ii) v2_short            |   2 | subs              |     2300 | mean -2.79; seeds [-3.85, -2.14]; CI<0: 2/5, CI>0: 0/5 | mean -0.346              |
| (vi) RL online vs (ii) v2_short            |   3 | all               |     6413 | mean +1.72; seeds [+0.14, +3.17]; CI<0: 0/5, CI>0: 1/5 | mean +0.191              |
| (vi) RL online vs (ii) v2_short            |   3 | newcomers         |     1420 | mean +4.32; seeds [+1.59, +7.00]; CI<0: 0/5, CI>0: 3/5 | mean +0.755              |
| (vi) RL online vs (ii) v2_short            |   3 | role_mixed_exante |     2148 | mean +2.30; seeds [+0.78, +4.54]; CI<0: 0/5, CI>0: 0/5 | mean +0.495              |
| (vi) RL online vs (ii) v2_short            |   3 | role_start_exante |     2036 | mean +0.33; seeds [-1.76, +2.14]; CI<0: 0/5, CI>0: 0/5 | mean -0.061              |
| (vi) RL online vs (ii) v2_short            |   3 | role_sub_exante   |     2229 | mean +2.44; seeds [+0.19, +4.42]; CI<0: 0/5, CI>0: 1/5 | mean +0.129              |
| (vi) RL online vs (ii) v2_short            |   3 | starters          |     4176 | mean +4.70; seeds [+1.80, +6.63]; CI<0: 0/5, CI>0: 4/5 | mean +0.618              |
| (vi) RL online vs (ii) v2_short            |   3 | subs              |     2237 | mean -3.83; seeds [-4.73, -2.96]; CI<0: 2/5, CI>0: 0/5 | mean -0.606              |
| (v) RL frozen vs (iv) best fixed α         |   1 | all               |     6775 | mean +1.13; seeds [+0.32, +2.40]; CI<0: 0/5, CI>0: 0/5 | mean +0.137              |
| (v) RL frozen vs (iv) best fixed α         |   1 | newcomers         |     1485 | mean +0.53; seeds [-1.47, +2.67]; CI<0: 0/5, CI>0: 0/5 | mean -0.009              |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_mixed_exante |     2308 | mean +1.70; seeds [-0.39, +3.57]; CI<0: 0/5, CI>0: 0/5 | mean +0.466              |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_start_exante |     2239 | mean +0.61; seeds [-0.78, +2.33]; CI<0: 0/5, CI>0: 0/5 | mean -0.112              |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_sub_exante   |     2228 | mean +1.06; seeds [-0.37, +2.44]; CI<0: 0/5, CI>0: 0/5 | mean +0.047              |
| (v) RL frozen vs (iv) best fixed α         |   1 | starters          |     4412 | mean +2.53; seeds [+1.18, +4.40]; CI<0: 0/5, CI>0: 3/5 | mean +0.424              |
| (v) RL frozen vs (iv) best fixed α         |   1 | subs              |     2363 | mean -1.49; seeds [-3.17, -0.57]; CI<0: 1/5, CI>0: 0/5 | mean -0.399              |
| (v) RL frozen vs (iv) best fixed α         |   2 | all               |     6596 | mean +0.92; seeds [-0.10, +2.31]; CI<0: 0/5, CI>0: 0/5 | mean +0.085              |
| (v) RL frozen vs (iv) best fixed α         |   2 | newcomers         |     1454 | mean +0.67; seeds [-1.88, +3.71]; CI<0: 0/5, CI>0: 0/5 | mean -0.031              |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_mixed_exante |     2217 | mean +2.18; seeds [+0.00, +3.45]; CI<0: 0/5, CI>0: 0/5 | mean +0.452              |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_start_exante |     2140 | mean +0.51; seeds [-0.96, +2.89]; CI<0: 0/5, CI>0: 0/5 | mean -0.100              |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_sub_exante   |     2239 | mean +0.07; seeds [-1.94, +1.03]; CI<0: 0/5, CI>0: 0/5 | mean -0.101              |
| (v) RL frozen vs (iv) best fixed α         |   2 | starters          |     4296 | mean +2.60; seeds [+0.60, +4.64]; CI<0: 0/5, CI>0: 2/5 | mean +0.436              |
| (v) RL frozen vs (iv) best fixed α         |   2 | subs              |     2300 | mean -2.22; seeds [-3.92, -1.41]; CI<0: 2/5, CI>0: 0/5 | mean -0.570              |
| (v) RL frozen vs (iv) best fixed α         |   3 | all               |     6413 | mean +0.68; seeds [-0.58, +1.78]; CI<0: 0/5, CI>0: 1/5 | mean +0.049              |
| (v) RL frozen vs (iv) best fixed α         |   3 | newcomers         |     1420 | mean +0.58; seeds [-1.82, +3.06]; CI<0: 0/5, CI>0: 0/5 | mean -0.101              |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_mixed_exante |     2148 | mean +1.47; seeds [-0.87, +3.67]; CI<0: 0/5, CI>0: 1/5 | mean +0.233              |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_start_exante |     2036 | mean +0.13; seeds [-1.42, +3.14]; CI<0: 0/5, CI>0: 0/5 | mean -0.123              |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_sub_exante   |     2229 | mean +0.43; seeds [-1.29, +2.23]; CI<0: 0/5, CI>0: 0/5 | mean +0.030              |
| (v) RL frozen vs (iv) best fixed α         |   3 | starters          |     4176 | mean +2.39; seeds [+0.04, +4.81]; CI<0: 0/5, CI>0: 2/5 | mean +0.405              |
| (v) RL frozen vs (iv) best fixed α         |   3 | subs              |     2237 | mean -2.50; seeds [-4.02, -1.74]; CI<0: 4/5, CI>0: 0/5 | mean -0.615              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | all               |     6775 | mean +2.36; seeds [+1.55, +3.63]; CI<0: 0/5, CI>0: 4/5 | mean +0.334              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | newcomers         |     1485 | mean +2.82; seeds [+0.82, +4.96]; CI<0: 0/5, CI>0: 2/5 | mean +0.405              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_mixed_exante |     2308 | mean +2.58; seeds [+0.49, +4.45]; CI<0: 0/5, CI>0: 0/5 | mean +0.533              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_start_exante |     2239 | mean +2.34; seeds [+0.96, +4.07]; CI<0: 0/5, CI>0: 1/5 | mean +0.273              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_sub_exante   |     2228 | mean +2.14; seeds [+0.71, +3.51]; CI<0: 0/5, CI>0: 0/5 | mean +0.188              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | starters          |     4412 | mean +6.30; seeds [+4.94, +8.17]; CI<0: 0/5, CI>0: 5/5 | mean +0.978              |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | subs              |     2363 | mean -5.00; seeds [-6.68, -4.08]; CI<0: 5/5, CI>0: 0/5 | mean -0.870              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | all               |     6596 | mean +2.20; seeds [+1.18, +3.58]; CI<0: 0/5, CI>0: 3/5 | mean +0.322              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | newcomers         |     1454 | mean +3.26; seeds [+0.71, +6.31]; CI<0: 0/5, CI>0: 3/5 | mean +0.504              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_mixed_exante |     2217 | mean +3.04; seeds [+0.86, +4.31]; CI<0: 0/5, CI>0: 0/5 | mean +0.520              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_start_exante |     2140 | mean +2.49; seeds [+1.02, +4.87]; CI<0: 0/5, CI>0: 1/5 | mean +0.441              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_sub_exante   |     2239 | mean +1.08; seeds [-0.93, +2.04]; CI<0: 0/5, CI>0: 0/5 | mean +0.012              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | starters          |     4296 | mean +6.53; seeds [+4.53, +8.56]; CI<0: 0/5, CI>0: 5/5 | mean +1.066              |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | subs              |     2300 | mean -5.89; seeds [-7.59, -5.08]; CI<0: 5/5, CI>0: 0/5 | mean -1.068              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | all               |     6413 | mean +1.75; seeds [+0.48, +2.84]; CI<0: 0/5, CI>0: 2/5 | mean +0.259              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | newcomers         |     1420 | mean +3.14; seeds [+0.73, +5.61]; CI<0: 0/5, CI>0: 3/5 | mean +0.457              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_mixed_exante |     2148 | mean +3.05; seeds [+0.71, +5.25]; CI<0: 0/5, CI>0: 1/5 | mean +0.685              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_start_exante |     2036 | mean +1.51; seeds [-0.04, +4.52]; CI<0: 0/5, CI>0: 0/5 | mean +0.228              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_sub_exante   |     2229 | mean +0.71; seeds [-1.01, +2.51]; CI<0: 0/5, CI>0: 0/5 | mean -0.122              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | starters          |     4176 | mean +5.93; seeds [+3.58, +8.35]; CI<0: 0/5, CI>0: 5/5 | mean +0.972              |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | subs              |     2237 | mean -6.05; seeds [-7.57, -5.30]; CI<0: 5/5, CI>0: 0/5 | mean -1.071              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | all               |     6775 | mean +3.15; seeds [+1.82, +4.50]; CI<0: 0/5, CI>0: 5/5 | mean +0.541              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | newcomers         |     1485 | mean +4.50; seeds [+1.98, +7.10]; CI<0: 0/5, CI>0: 4/5 | mean +0.849              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_mixed_exante |     2308 | mean +4.11; seeds [+1.28, +7.17]; CI<0: 0/5, CI>0: 2/5 | mean +0.803              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_start_exante |     2239 | mean +2.84; seeds [+1.55, +3.56]; CI<0: 0/5, CI>0: 0/5 | mean +0.495              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_sub_exante   |     2228 | mean +2.47; seeds [+1.04, +3.91]; CI<0: 0/5, CI>0: 1/5 | mean +0.315              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | starters          |     4412 | mean +7.53; seeds [+5.47, +9.52]; CI<0: 0/5, CI>0: 5/5 | mean +1.261              |
| (vi) RL online vs (iii) v2_long b=0        |   1 | subs              |     2363 | mean -5.02; seeds [-5.90, -3.93]; CI<0: 5/5, CI>0: 0/5 | mean -0.803              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | all               |     6596 | mean +3.29; seeds [+1.81, +4.62]; CI<0: 0/5, CI>0: 5/5 | mean +0.601              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | newcomers         |     1454 | mean +5.23; seeds [+2.50, +8.79]; CI<0: 0/5, CI>0: 5/5 | mean +1.007              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_mixed_exante |     2217 | mean +5.04; seeds [+2.23, +7.74]; CI<0: 0/5, CI>0: 3/5 | mean +0.968              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_start_exante |     2140 | mean +3.09; seeds [+1.85, +4.45]; CI<0: 0/5, CI>0: 2/5 | mean +0.661              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_sub_exante   |     2239 | mean +1.75; seeds [-0.36, +3.21]; CI<0: 0/5, CI>0: 1/5 | mean +0.180              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | starters          |     4296 | mean +8.00; seeds [+5.46, +9.78]; CI<0: 0/5, CI>0: 5/5 | mean +1.403              |
| (vi) RL online vs (iii) v2_long b=0        |   2 | subs              |     2300 | mean -5.53; seeds [-6.59, -4.88]; CI<0: 5/5, CI>0: 0/5 | mean -0.897              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | all               |     6413 | mean +2.87; seeds [+1.29, +4.32]; CI<0: 0/5, CI>0: 4/5 | mean +0.554              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | newcomers         |     1420 | mean +4.81; seeds [+2.08, +7.48]; CI<0: 0/5, CI>0: 5/5 | mean +0.861              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_mixed_exante |     2148 | mean +5.00; seeds [+3.49, +7.25]; CI<0: 0/5, CI>0: 5/5 | mean +1.180              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_start_exante |     2036 | mean +2.39; seeds [+0.30, +4.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.549              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_sub_exante   |     2229 | mean +1.25; seeds [-0.99, +3.24]; CI<0: 0/5, CI>0: 0/5 | mean -0.044              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | starters          |     4176 | mean +7.60; seeds [+4.70, +9.54]; CI<0: 0/5, CI>0: 5/5 | mean +1.371              |
| (vi) RL online vs (iii) v2_long b=0        |   3 | subs              |     2237 | mean -5.96; seeds [-6.86, -5.09]; CI<0: 5/5, CI>0: 0/5 | mean -0.970              |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | all               |     6775 | +1.23 [-0.03, +2.48]                                   | +0.197 [-0.140, +0.533]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | newcomers         |     1485 | +2.29 [-0.86, +5.57]                                   | +0.414 [-0.350, +1.168]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_mixed_exante |     2308 | +0.89 [-1.52, +3.22]                                   | +0.067 [-0.443, +0.539]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_start_exante |     2239 | +1.74 [-0.74, +4.24]                                   | +0.385 [-0.578, +1.398]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_sub_exante   |     2228 | +1.08 [-1.04, +3.07]                                   | +0.142 [-0.218, +0.487]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | starters          |     4412 | +3.77 [+1.76, +6.01]                                   | +0.554 [+0.016, +1.128]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | subs              |     2363 | -3.51 [-5.22, -1.75]                                   | -0.471 [-0.861, -0.082]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | all               |     6596 | +1.27 [+0.01, +2.58]                                   | +0.237 [-0.125, +0.587]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | newcomers         |     1454 | +2.59 [-0.39, +5.68]                                   | +0.535 [-0.162, +1.211]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_mixed_exante |     2217 | +0.86 [-1.77, +3.59]                                   | +0.067 [-0.439, +0.619]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_start_exante |     2140 | +1.98 [-0.61, +4.48]                                   | +0.541 [-0.470, +1.550]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_sub_exante   |     2239 | +1.01 [-0.85, +2.98]                                   | +0.113 [-0.204, +0.436]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | starters          |     4296 | +3.92 [+1.84, +5.96]                                   | +0.630 [+0.036, +1.216]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | subs              |     2300 | -3.67 [-5.36, -2.01]                                   | -0.498 [-0.912, -0.098]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | all               |     6413 | +1.07 [-0.21, +2.30]                                   | +0.210 [-0.158, +0.560]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | newcomers         |     1420 | +2.55 [-0.42, +5.55]                                   | +0.558 [-0.141, +1.233]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_mixed_exante |     2148 | +1.58 [-0.95, +4.38]                                   | +0.452 [-0.045, +1.021]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_start_exante |     2036 | +1.38 [-1.40, +4.15]                                   | +0.351 [-0.763, +1.449]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_sub_exante   |     2229 | +0.28 [-1.90, +2.26]                                   | -0.151 [-0.539, +0.197]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | starters          |     4176 | +3.54 [+1.57, +5.62]                                   | +0.567 [-0.009, +1.131]  |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | subs              |     2237 | -3.56 [-5.29, -1.75]                                   | -0.456 [-0.886, -0.022]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | all               |     6775 | +0.12 [-1.74, +2.07]                                   | -0.017 [-0.464, +0.446]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | newcomers         |     1485 | -0.10 [-3.10, +2.73]                                   | +0.114 [-0.617, +0.837]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_mixed_exante |     2308 | -0.52 [-5.02, +4.14]                                   | +0.067 [-0.862, +1.039]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_start_exante |     2239 | +1.13 [-2.66, +5.23]                                   | +0.042 [-0.986, +1.128]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_sub_exante   |     2228 | -0.21 [-3.18, +2.58]                                   | -0.164 [-0.638, +0.299]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | starters          |     4412 | -1.91 [-4.66, +0.70]                                   | -0.485 [-1.174, +0.167]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | subs              |     2363 | +3.92 [+1.34, +6.74]                                   | +0.855 [+0.347, +1.389]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | all               |     6596 | -1.00 [-2.83, +0.95]                                   | -0.271 [-0.701, +0.151]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | newcomers         |     1454 | -0.34 [-3.04, +1.99]                                   | -0.027 [-0.711, +0.579]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_mixed_exante |     2217 | -2.58 [-6.93, +1.66]                                   | -0.321 [-1.238, +0.583]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_start_exante |     2140 | -0.07 [-4.36, +4.55]                                   | -0.283 [-1.376, +0.828]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_sub_exante   |     2239 | -0.32 [-2.99, +2.40]                                   | -0.210 [-0.670, +0.242]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | starters          |     4296 | -3.00 [-5.68, -0.36]                                   | -0.710 [-1.300, -0.119]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | subs              |     2300 | +2.74 [+0.16, +5.54]                                   | +0.550 [-0.011, +1.106]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | all               |     6413 | -1.15 [-2.99, +0.67]                                   | -0.363 [-0.755, +0.037]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | newcomers         |     1420 | -0.48 [-3.28, +2.10]                                   | -0.106 [-0.814, +0.532]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_mixed_exante |     2148 | -2.70 [-6.29, +0.90]                                   | -0.685 [-1.443, +0.122]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_start_exante |     2036 | -2.06 [-5.96, +1.78]                                   | -0.610 [-1.701, +0.475]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_sub_exante   |     2229 | +1.19 [-1.88, +4.25]                                   | +0.172 [-0.429, +0.747]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | starters          |     4176 | -2.90 [-5.64, -0.25]                                   | -0.752 [-1.348, -0.202]  |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | subs              |     2237 | +2.13 [-0.48, +4.75]                                   | +0.363 [-0.195, +0.890]  |
| (ii) v2_short vs (i) base rate             |   1 | all               |     6775 | -27.16 [-32.56, -21.32]                                | -6.012 [-7.436, -4.481]  |
| (ii) v2_short vs (i) base rate             |   1 | newcomers         |     1485 | -22.44 [-34.31, -10.03]                                | -5.023 [-7.591, -2.548]  |
| (ii) v2_short vs (i) base rate             |   1 | role_mixed_exante |     2308 | -23.24 [-31.56, -14.80]                                | -5.287 [-7.315, -3.279]  |
| (ii) v2_short vs (i) base rate             |   1 | role_start_exante |     2239 | -33.37 [-44.94, -21.47]                                | -8.494 [-12.087, -4.986] |
| (ii) v2_short vs (i) base rate             |   1 | role_sub_exante   |     2228 | -24.97 [-33.68, -16.33]                                | -4.268 [-5.660, -2.919]  |
| (ii) v2_short vs (i) base rate             |   1 | starters          |     4412 | -25.12 [-32.02, -17.32]                                | -6.873 [-8.802, -4.852]  |
| (ii) v2_short vs (i) base rate             |   1 | subs              |     2363 | -30.97 [-36.51, -25.20]                                | -4.404 [-5.650, -3.130]  |
| (ii) v2_short vs (i) base rate             |   2 | all               |     6596 | -24.58 [-29.67, -19.15]                                | -5.336 [-6.694, -3.913]  |
| (ii) v2_short vs (i) base rate             |   2 | newcomers         |     1454 | -21.17 [-32.48, -8.65]                                 | -4.600 [-6.955, -2.174]  |
| (ii) v2_short vs (i) base rate             |   2 | role_mixed_exante |     2217 | -23.72 [-31.66, -15.85]                                | -5.293 [-7.212, -3.368]  |
| (ii) v2_short vs (i) base rate             |   2 | role_start_exante |     2140 | -29.07 [-40.48, -16.24]                                | -7.160 [-10.763, -3.346] |
| (ii) v2_short vs (i) base rate             |   2 | role_sub_exante   |     2239 | -21.13 [-30.20, -11.83]                                | -3.635 [-5.035, -2.193]  |
| (ii) v2_short vs (i) base rate             |   2 | starters          |     4296 | -22.23 [-30.04, -14.72]                                | -6.111 [-8.249, -4.037]  |
| (ii) v2_short vs (i) base rate             |   2 | subs              |     2300 | -28.96 [-34.39, -23.88]                                | -3.889 [-5.222, -2.746]  |
| (ii) v2_short vs (i) base rate             |   3 | all               |     6413 | -25.51 [-30.38, -19.97]                                | -5.596 [-6.924, -4.161]  |
| (ii) v2_short vs (i) base rate             |   3 | newcomers         |     1420 | -20.40 [-31.65, -8.72]                                 | -4.242 [-6.635, -1.977]  |
| (ii) v2_short vs (i) base rate             |   3 | role_mixed_exante |     2148 | -22.74 [-30.77, -15.00]                                | -4.865 [-6.767, -3.053]  |
| (ii) v2_short vs (i) base rate             |   3 | role_start_exante |     2036 | -33.42 [-44.97, -21.94]                                | -8.472 [-12.102, -4.926] |
| (ii) v2_short vs (i) base rate             |   3 | role_sub_exante   |     2229 | -20.95 [-30.14, -11.75]                                | -3.675 [-5.181, -2.256]  |
| (ii) v2_short vs (i) base rate             |   3 | starters          |     4176 | -24.44 [-31.58, -17.33]                                | -6.697 [-8.705, -4.705]  |
| (ii) v2_short vs (i) base rate             |   3 | subs              |     2237 | -27.49 [-32.98, -21.73]                                | -3.542 [-4.844, -2.225]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | all               |     6775 | +0.20 [-0.13, +0.54]                                   | +0.030 [-0.044, +0.111]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | newcomers         |     1485 | +0.19 [-0.68, +1.11]                                   | -0.004 [-0.174, +0.175]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_mixed_exante |     2308 | +0.27 [-0.22, +0.79]                                   | +0.033 [-0.085, +0.165]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_start_exante |     2239 | +0.27 [+0.01, +0.56]                                   | +0.036 [-0.045, +0.128]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_sub_exante   |     2228 | +0.04 [-0.86, +0.99]                                   | +0.019 [-0.161, +0.208]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | starters          |     4412 | +0.22 [-0.22, +0.73]                                   | +0.029 [-0.078, +0.145]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | subs              |     2363 | +0.15 [-0.39, +0.68]                                   | +0.031 [-0.087, +0.140]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | all               |     6596 | +0.14 [-0.15, +0.43]                                   | +0.019 [-0.045, +0.091]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | newcomers         |     1454 | -0.09 [-0.77, +0.58]                                   | -0.043 [-0.183, +0.099]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_mixed_exante |     2217 | +0.21 [-0.18, +0.65]                                   | +0.021 [-0.078, +0.122]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_start_exante |     2140 | +0.02 [-0.17, +0.21]                                   | -0.002 [-0.061, +0.054]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_sub_exante   |     2239 | +0.18 [-0.63, +0.97]                                   | +0.039 [-0.113, +0.195]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | starters          |     4296 | +0.11 [-0.32, +0.53]                                   | +0.007 [-0.086, +0.101]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | subs              |     2300 | +0.20 [-0.27, +0.65]                                   | +0.042 [-0.066, +0.142]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | all               |     6413 | +0.16 [-0.23, +0.61]                                   | +0.033 [-0.061, +0.134]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | newcomers         |     1420 | -0.14 [-1.12, +0.81]                                   | -0.046 [-0.237, +0.137]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_mixed_exante |     2148 | +0.50 [-0.03, +1.02]                                   | +0.128 [-0.013, +0.267]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_start_exante |     2036 | -0.02 [-0.23, +0.21]                                   | -0.016 [-0.084, +0.055]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_sub_exante   |     2229 | -0.00 [-1.04, +1.14]                                   | -0.013 [-0.238, +0.227]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | starters          |     4176 | -0.04 [-0.63, +0.54]                                   | -0.014 [-0.144, +0.118]  |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | subs              |     2237 | +0.53 [-0.12, +1.14]                                   | +0.122 [-0.022, +0.256]  |

### Per-seed paired CIs, RL frozen vs v2_short (all players, Δlog loss ×1000)

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +3.01 [+0.44, +5.69] | +1.38 [-0.96, +3.82] | +0.83 [-1.64, +3.36] |
| v2_long_rl_frozen_s1 | +1.68 [-1.06, +4.49] | +0.20 [-2.26, +2.77] | -0.49 [-2.95, +1.92] |
| v2_long_rl_frozen_s2 | +1.84 [-0.52, +4.30] | +0.18 [-1.96, +2.39] | -0.67 [-3.03, +1.73] |
| v2_long_rl_frozen_s3 | +2.13 [+0.14, +4.12] | +1.64 [-0.59, +3.77] | +1.65 [-0.78, +4.11] |
| v2_long_rl_frozen_s4 | +3.75 [+0.86, +6.70] | +2.59 [+0.01, +5.32] | +1.69 [-0.87, +4.43] |

### Per-seed paired CIs, RL online vs v2_short

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_online_s0 | +4.63 [+2.40, +6.95] | +3.63 [+1.46, +5.85] | +3.17 [+0.70, +5.77] |
| v2_long_rl_online_s1 | +2.70 [-0.05, +5.57] | +1.73 [-0.51, +4.29] | +0.98 [-1.54, +3.47] |
| v2_long_rl_online_s2 | +1.94 [-0.39, +4.36] | +0.81 [-1.44, +3.16] | +0.14 [-2.44, +2.71] |
| v2_long_rl_online_s3 | +2.75 [+0.65, +4.84] | +1.71 [-0.40, +3.78] | +1.76 [-0.60, +4.19] |
| v2_long_rl_online_s4 | +4.38 [+1.74, +7.08] | +3.57 [+1.16, +6.27] | +2.56 [-0.08, +5.18] |

### Per-seed paired CIs, RL frozen vs v2_long b=0

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +2.88 [+0.89, +5.09] | +2.38 [+0.53, +4.37] | +1.98 [-0.13, +4.10] |
| v2_long_rl_frozen_s1 | +1.55 [-0.43, +3.54] | +1.20 [-0.76, +3.35] | +0.65 [-1.33, +2.72] |
| v2_long_rl_frozen_s2 | +1.72 [+0.15, +3.23] | +1.18 [-0.33, +2.65] | +0.48 [-1.23, +2.03] |
| v2_long_rl_frozen_s3 | +2.00 [+0.31, +3.75] | +2.64 [+0.74, +4.63] | +2.80 [+0.74, +4.87] |
| v2_long_rl_frozen_s4 | +3.63 [+0.98, +6.51] | +3.58 [+0.90, +6.49] | +2.84 [+0.28, +5.60] |

### Per-seed paired CIs, RL frozen vs best fixed α

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +1.65 [-0.18, +3.65] | +1.11 [-0.68, +3.06] | +0.91 [-1.14, +2.90] |
| v2_long_rl_frozen_s1 | +0.32 [-1.50, +2.16] | -0.07 [-1.83, +1.97] | -0.41 [-2.24, +1.49] |
| v2_long_rl_frozen_s2 | +0.49 [-1.04, +2.12] | -0.10 [-1.58, +1.51] | -0.58 [-2.27, +1.16] |
| v2_long_rl_frozen_s3 | +0.77 [-0.76, +2.35] | +1.36 [-0.15, +2.95] | +1.73 [+0.06, +3.38] |
| v2_long_rl_frozen_s4 | +2.40 [-0.02, +4.95] | +2.31 [-0.16, +4.91] | +1.78 [-0.52, +4.03] |

### Absolute metrics (all players)

| model                  |   h |    n | log loss                |   Brier |   mean p |   rate |    ECE |
|:-----------------------|----:|-----:|:------------------------|--------:|---------:|-------:|-------:|
| a_base_rate            |   1 | 6775 | 0.3589 [0.3467, 0.3715] |  0.1024 |    0.127 |  0.116 | 0.0108 |
| c_pooled_lr_v1         |   1 | 6775 | 0.3319 [0.3196, 0.3444] |  0.0965 |    0.114 |  0.116 | 0.0063 |
| v2_long_b0             |   1 | 6775 | 0.3318 [0.3198, 0.3441] |  0.0964 |    0.116 |  0.116 | 0.0109 |
| v2_long_fixed_a0.05_w3 |   1 | 6775 | 0.3331 [0.3204, 0.3457] |  0.0966 |    0.112 |  0.116 | 0.0119 |
| v2_long_rl_frozen_s0   |   1 | 6775 | 0.3347 [0.3215, 0.3479] |  0.0969 |    0.106 |  0.116 | 0.0145 |
| v2_long_rl_frozen_s1   |   1 | 6775 | 0.3334 [0.3201, 0.3466] |  0.0966 |    0.103 |  0.116 | 0.0161 |
| v2_long_rl_frozen_s2   |   1 | 6775 | 0.3335 [0.3207, 0.3465] |  0.0966 |    0.106 |  0.116 | 0.0133 |
| v2_long_rl_frozen_s3   |   1 | 6775 | 0.3338 [0.3210, 0.3467] |  0.0966 |    0.106 |  0.116 | 0.0139 |
| v2_long_rl_frozen_s4   |   1 | 6775 | 0.3354 [0.3220, 0.3492] |  0.097  |    0.105 |  0.116 | 0.0162 |
| v2_long_rl_online_s0   |   1 | 6775 | 0.3363 [0.3232, 0.3499] |  0.0973 |    0.105 |  0.116 | 0.0169 |
| v2_long_rl_online_s1   |   1 | 6775 | 0.3344 [0.3212, 0.3473] |  0.0969 |    0.104 |  0.116 | 0.0166 |
| v2_long_rl_online_s2   |   1 | 6775 | 0.3336 [0.3207, 0.3468] |  0.0967 |    0.107 |  0.116 | 0.0143 |
| v2_long_rl_online_s3   |   1 | 6775 | 0.3344 [0.3217, 0.3474] |  0.0967 |    0.105 |  0.116 | 0.0143 |
| v2_long_rl_online_s4   |   1 | 6775 | 0.3361 [0.3226, 0.3494] |  0.0972 |    0.105 |  0.116 | 0.017  |
| v2_short               |   1 | 6775 | 0.3317 [0.3194, 0.3441] |  0.0964 |    0.114 |  0.116 | 0.0057 |
| a_base_rate            |   2 | 6596 | 0.3597 [0.3466, 0.3727] |  0.1028 |    0.127 |  0.116 | 0.0107 |
| c_pooled_lr_v1         |   2 | 6596 | 0.3352 [0.3224, 0.3478] |  0.0974 |    0.115 |  0.116 | 0.0083 |
| v2_long_b0             |   2 | 6596 | 0.3341 [0.3220, 0.3462] |  0.0972 |    0.117 |  0.116 | 0.0127 |
| v2_long_fixed_a0.05_w3 |   2 | 6596 | 0.3354 [0.3228, 0.3477] |  0.0974 |    0.113 |  0.116 | 0.0134 |
| v2_long_rl_frozen_s0   |   2 | 6596 | 0.3365 [0.3236, 0.3494] |  0.0975 |    0.108 |  0.116 | 0.0152 |
| v2_long_rl_frozen_s1   |   2 | 6596 | 0.3353 [0.3220, 0.3486] |  0.0973 |    0.105 |  0.116 | 0.0172 |
| v2_long_rl_frozen_s2   |   2 | 6596 | 0.3353 [0.3223, 0.3479] |  0.0972 |    0.108 |  0.116 | 0.0135 |
| v2_long_rl_frozen_s3   |   2 | 6596 | 0.3367 [0.3240, 0.3497] |  0.0976 |    0.107 |  0.116 | 0.0173 |
| v2_long_rl_frozen_s4   |   2 | 6596 | 0.3377 [0.3240, 0.3512] |  0.0977 |    0.106 |  0.116 | 0.0175 |
| v2_long_rl_online_s0   |   2 | 6596 | 0.3387 [0.3257, 0.3521] |  0.098  |    0.106 |  0.116 | 0.0165 |
| v2_long_rl_online_s1   |   2 | 6596 | 0.3368 [0.3239, 0.3498] |  0.0977 |    0.105 |  0.116 | 0.0195 |
| v2_long_rl_online_s2   |   2 | 6596 | 0.3359 [0.3229, 0.3486] |  0.0974 |    0.108 |  0.116 | 0.0143 |
| v2_long_rl_online_s3   |   2 | 6596 | 0.3368 [0.3241, 0.3497] |  0.0976 |    0.107 |  0.116 | 0.0162 |
| v2_long_rl_online_s4   |   2 | 6596 | 0.3387 [0.3250, 0.3522] |  0.098  |    0.106 |  0.116 | 0.0179 |
| v2_short               |   2 | 6596 | 0.3351 [0.3223, 0.3476] |  0.0974 |    0.115 |  0.116 | 0.0093 |
| a_base_rate            |   3 | 6413 | 0.3591 [0.3462, 0.3724] |  0.1026 |    0.127 |  0.116 | 0.0108 |
| c_pooled_lr_v1         |   3 | 6413 | 0.3338 [0.3220, 0.3463] |  0.097  |    0.115 |  0.116 | 0.0073 |
| v2_long_b0             |   3 | 6413 | 0.3325 [0.3209, 0.3449] |  0.0966 |    0.117 |  0.116 | 0.0085 |
| v2_long_fixed_a0.05_w3 |   3 | 6413 | 0.3335 [0.3217, 0.3460] |  0.0968 |    0.113 |  0.116 | 0.0107 |
| v2_long_rl_frozen_s0   |   3 | 6413 | 0.3345 [0.3221, 0.3475] |  0.0969 |    0.108 |  0.116 | 0.0147 |
| v2_long_rl_frozen_s1   |   3 | 6413 | 0.3331 [0.3205, 0.3463] |  0.0967 |    0.105 |  0.116 | 0.0144 |
| v2_long_rl_frozen_s2   |   3 | 6413 | 0.3330 [0.3205, 0.3456] |  0.0965 |    0.108 |  0.116 | 0.0125 |
| v2_long_rl_frozen_s3   |   3 | 6413 | 0.3353 [0.3228, 0.3484] |  0.0971 |    0.107 |  0.116 | 0.0151 |
| v2_long_rl_frozen_s4   |   3 | 6413 | 0.3353 [0.3225, 0.3489] |  0.0971 |    0.106 |  0.116 | 0.0161 |
| v2_long_rl_online_s0   |   3 | 6413 | 0.3368 [0.3243, 0.3500] |  0.0974 |    0.106 |  0.116 | 0.0176 |
| v2_long_rl_online_s1   |   3 | 6413 | 0.3346 [0.3224, 0.3475] |  0.097  |    0.105 |  0.116 | 0.0157 |
| v2_long_rl_online_s2   |   3 | 6413 | 0.3338 [0.3213, 0.3463] |  0.0967 |    0.108 |  0.116 | 0.0138 |
| v2_long_rl_online_s3   |   3 | 6413 | 0.3354 [0.3227, 0.3485] |  0.0971 |    0.107 |  0.116 | 0.014  |
| v2_long_rl_online_s4   |   3 | 6413 | 0.3362 [0.3234, 0.3491] |  0.0974 |    0.106 |  0.116 | 0.0162 |
| v2_short               |   3 | 6413 | 0.3336 [0.3218, 0.3461] |  0.097  |    0.115 |  0.116 | 0.0049 |

### Action distribution in the evaluation season (share of decisions)

|              |   α=0 |   α=0.05 |   α=0.1 |   α=0.2 |   α=0.4 |
|:-------------|------:|---------:|--------:|--------:|--------:|
| rl_frozen_s0 | 0.543 |    0.185 |   0.067 |   0.064 |   0.142 |
| rl_online_s0 | 0.51  |    0.189 |   0.075 |   0.072 |   0.155 |
| rl_frozen_s1 | 0.574 |    0.217 |   0.091 |   0.091 |   0.027 |
| rl_online_s1 | 0.521 |    0.167 |   0.113 |   0.101 |   0.098 |
| rl_frozen_s2 | 0.514 |    0.183 |   0.181 |   0.092 |   0.03  |
| rl_online_s2 | 0.482 |    0.205 |   0.159 |   0.102 |   0.051 |
| rl_frozen_s3 | 0.462 |    0.2   |   0.111 |   0.066 |   0.16  |
| rl_online_s3 | 0.461 |    0.176 |   0.13  |   0.083 |   0.149 |
| rl_frozen_s4 | 0.457 |    0.162 |   0.109 |   0.127 |   0.145 |
| rl_online_s4 | 0.41  |    0.183 |   0.122 |   0.176 |   0.11  |
