# Phase 2b validation (2024-25) — generated 2026-11-27T14:20:36Z

## Tuning grids (validation; selection is optimistic by construction)

v2_long long-run shrinkage k (pseudo-90s), mean log loss over h=1..3:

|   k_long |   mean_logloss |
|---------:|---------------:|
|      2.5 |        0.33514 |
|      5   |        0.33507 |
|     10   |        0.33527 |
|     20   |        0.33577 |

Fixed α on v2_long (Δ vs v2_long b=0 ×1000):

|   W |   alpha |   mean_logloss |   vs_b0_x1000 |
|----:|--------:|---------------:|--------------:|
|   3 |    0.05 |        0.336   |       0.93717 |
|   3 |    0.1  |        0.33854 |       3.4717  |
|   3 |    0.2  |        0.34362 |       8.55125 |
|   3 |    0.4  |        0.35275 |      17.6808  |
|   5 |    0.05 |        0.3367  |       1.63211 |
|   5 |    0.1  |        0.33964 |       4.56877 |
|   5 |    0.2  |        0.34514 |      10.07    |
|   5 |    0.4  |        0.35346 |      18.3967  |
|   8 |    0.05 |        0.33688 |       1.80874 |
|   8 |    0.1  |        0.3397  |       4.63434 |
|   8 |    0.2  |        0.34456 |       9.49503 |
|   8 |    0.4  |        0.35093 |      15.8649  |

RL on v2_long (mean over 5 seeds):

|   W |   gamma |   frozen_ll |   frozen_sd |   online_ll |   online_sd |   frac_alpha0 |   frozen_vs_b0_x1000 |   online_vs_b0_x1000 |
|----:|--------:|------------:|------------:|------------:|------------:|--------------:|---------------------:|---------------------:|
|   3 |    0.8  |     0.33787 |     0.00079 |     0.33803 |     0.00061 |       0.41179 |              2.79779 |              2.96365 |
|   3 |    0.9  |     0.33843 |     0.00146 |     0.33875 |     0.00087 |       0.39016 |              3.36004 |              3.68356 |
|   3 |    0.95 |     0.33805 |     0.00158 |     0.33843 |     0.0017  |       0.38001 |              2.9816  |              3.36366 |
|   5 |    0.8  |     0.33892 |     0.00098 |     0.33915 |     0.0007  |       0.41885 |              3.85464 |              4.07947 |
|   5 |    0.9  |     0.33837 |     0.00201 |     0.33859 |     0.00133 |       0.43957 |              3.30138 |              3.52258 |
|   5 |    0.95 |     0.33837 |     0.00085 |     0.33864 |     0.00108 |       0.37371 |              3.2982  |              3.5693  |
|   8 |    0.8  |     0.339   |     0.00144 |     0.33906 |     0.00074 |       0.44023 |              3.92987 |              3.98946 |
|   8 |    0.9  |     0.3386  |     0.00115 |     0.33864 |     0.00065 |       0.43304 |              3.53569 |              3.57177 |
|   8 |    0.95 |     0.33928 |     0.0008  |     0.33936 |     0.00041 |       0.39102 |              4.21527 |              4.28934 |

Chosen → `reports/phase2b_config.json`: `{"k_long": 5.0, "fixed": {"alpha": 0.05, "W": 3}, "rl": {"W": 3, "gamma": 0.8}, "live": {"mode": "frozen", "seed": 0, "why": "mean validation log loss at the chosen W/gamma over 5 seeds: frozen 0.33787, online 0.33803"}}`

Fit seasons: 2022-23, 2023-24 (rows per h: {1: 11158, 2: 10982, 3: 10821}). Evaluate: validation 2024-25.
Config (frozen on validation at 2026-11-27T14:20:31Z): v2_long k_long=5; fixed α=0.05, W=3; RL W=3, γ=0.8; 50 passes, ε 0.3→0.05, step 0.05 per deadline batch, seeds [0, 1, 2, 3, 4]; online ε=0.05. State: count × surprise × role × b.
Training env: 11,200 decisions in 918 player-seasons. Eval env: 7,173 decisions in 434 player-seasons.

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
| (1, 'a_base_rate')    | 0.3727 (+0.0 [+0.0, +0.0])    | 0.4439 (+0.0 [+0.0, +0.0])    | 0.2438 (+0.0 [+0.0, +0.0])    | 0.2704 (+0.0 [+0.0, +0.0])    |
| (1, 'c_pooled_lr_v1') | 0.3346 (-38.1 [-44.7, -31.4]) | 0.3984 (-45.5 [-54.4, -36.3]) | 0.2192 (-24.6 [-30.6, -18.5]) | 0.2377 (-32.7 [-43.4, -21.7]) |
| (1, 'v2_long_b0')     | 0.3338 (-38.9 [-45.7, -32.4]) | 0.3946 (-49.3 [-58.6, -40.1]) | 0.2237 (-20.1 [-25.7, -13.8]) | 0.2376 (-32.8 [-43.4, -22.0]) |
| (1, 'v2_short')       | 0.3345 (-38.2 [-44.7, -31.7]) | 0.3985 (-45.4 [-54.1, -36.3]) | 0.2186 (-25.1 [-31.1, -19.1]) | 0.2374 (-32.9 [-43.6, -21.9]) |
| (2, 'a_base_rate')    | 0.3738 (+0.0 [+0.0, +0.0])    | 0.4452 (+0.0 [+0.0, +0.0])    | 0.2444 (+0.0 [+0.0, +0.0])    | 0.2714 (+0.0 [+0.0, +0.0])    |
| (2, 'c_pooled_lr_v1') | 0.3363 (-37.5 [-44.1, -30.5]) | 0.3993 (-45.9 [-55.4, -36.6]) | 0.2222 (-22.2 [-28.5, -15.8]) | 0.2398 (-31.6 [-43.6, -20.0]) |
| (2, 'v2_long_b0')     | 0.3353 (-38.5 [-45.2, -31.7]) | 0.3953 (-49.9 [-59.3, -40.6]) | 0.2264 (-18.0 [-23.5, -11.8]) | 0.2394 (-32.0 [-43.4, -21.0]) |
| (2, 'v2_short')       | 0.3363 (-37.6 [-44.2, -30.6]) | 0.3995 (-45.8 [-55.2, -36.5]) | 0.2216 (-22.8 [-29.2, -16.5]) | 0.2395 (-31.9 [-43.8, -20.4]) |
| (3, 'a_base_rate')    | 0.3735 (+0.0 [+0.0, +0.0])    | 0.4434 (+0.0 [+0.0, +0.0])    | 0.2461 (+0.0 [+0.0, +0.0])    | 0.2711 (+0.0 [+0.0, +0.0])    |
| (3, 'c_pooled_lr_v1') | 0.3368 (-36.7 [-43.7, -29.7]) | 0.3964 (-47.1 [-56.7, -37.3]) | 0.2283 (-17.8 [-24.1, -11.3]) | 0.2396 (-31.4 [-43.8, -19.3]) |
| (3, 'v2_long_b0')     | 0.3361 (-37.4 [-44.8, -30.6]) | 0.3934 (-50.1 [-59.9, -40.6]) | 0.2318 (-14.3 [-20.5, -8.2])  | 0.2392 (-31.9 [-43.4, -20.4]) |
| (3, 'v2_short')       | 0.3367 (-36.8 [-43.8, -29.9]) | 0.3966 (-46.8 [-56.3, -37.1]) | 0.2274 (-18.6 [-24.9, -12.0]) | 0.2393 (-31.8 [-44.3, -19.7]) |

Paired Δlog loss vs v2_short ×1000 [95% CI] (negative = better than v2_short)

|                       | all                     | starters                | subs                    | newcomers               |
|:----------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | +38.20 [+31.70, +44.74] | +45.40 [+36.29, +54.15] | +25.15 [+19.05, +31.07] | +32.94 [+21.89, +43.60] |
| (1, 'c_pooled_lr_v1') | +0.11 [-0.25, +0.49]    | -0.14 [-0.60, +0.33]    | +0.57 [-0.13, +1.36]    | +0.26 [-0.39, +0.95]    |
| (1, 'v2_long_b0')     | -0.69 [-2.82, +1.56]    | -3.86 [-6.87, -0.93]    | +5.07 [+2.75, +7.52]    | +0.14 [-1.58, +1.88]    |
| (2, 'a_base_rate')    | +37.58 [+30.64, +44.16] | +45.76 [+36.55, +55.17] | +22.75 [+16.47, +29.16] | +31.91 [+20.40, +43.79] |
| (2, 'c_pooled_lr_v1') | +0.09 [-0.17, +0.33]    | -0.15 [-0.46, +0.18]    | +0.53 [+0.02, +1.05]    | +0.27 [-0.24, +0.83]    |
| (2, 'v2_long_b0')     | -0.97 [-3.09, +1.25]    | -4.15 [-7.14, -1.09]    | +4.80 [+2.32, +7.16]    | -0.13 [-1.57, +1.30]    |
| (3, 'a_base_rate')    | +36.83 [+29.93, +43.76] | +46.82 [+37.15, +56.34] | +18.64 [+11.97, +24.90] | +31.82 [+19.71, +44.29] |
| (3, 'c_pooled_lr_v1') | +0.13 [-0.19, +0.43]    | -0.26 [-0.66, +0.18]    | +0.83 [+0.19, +1.45]    | +0.37 [-0.27, +0.99]    |
| (3, 'v2_long_b0')     | -0.56 [-3.04, +2.08]    | -3.26 [-6.49, +0.22]    | +4.34 [+1.72, +7.00]    | -0.11 [-1.65, +1.45]    |

Calibration by role: mean predicted p vs observed rate. `starters`/`subs` = did he start THIS match (ex post, unknowable at the deadline); `role_*_exante` = start-rate band known at the deadline (< 0.33 / middle / > 0.67)

|                       | starters                | subs                    | role_sub_exante         | role_mixed_exante       | role_start_exante       |
|:----------------------|:------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | 0.129 vs 0.160 (n=4516) | 0.129 vs 0.055 (n=2493) | 0.129 vs 0.077 (n=2336) | 0.129 vs 0.098 (n=2245) | 0.129 vs 0.190 (n=2428) |
| (1, 'c_pooled_lr_v1') | 0.149 vs 0.160 (n=4516) | 0.097 vs 0.055 (n=2493) | 0.085 vs 0.077 (n=2336) | 0.114 vs 0.098 (n=2245) | 0.191 vs 0.190 (n=2428) |
| (1, 'v2_long_b0')     | 0.153 vs 0.160 (n=4516) | 0.104 vs 0.055 (n=2493) | 0.087 vs 0.077 (n=2336) | 0.120 vs 0.098 (n=2245) | 0.197 vs 0.190 (n=2428) |
| (1, 'v2_short')       | 0.149 vs 0.160 (n=4516) | 0.095 vs 0.055 (n=2493) | 0.083 vs 0.077 (n=2336) | 0.114 vs 0.098 (n=2245) | 0.189 vs 0.190 (n=2428) |
| (2, 'a_base_rate')    | 0.129 vs 0.161 (n=4397) | 0.129 vs 0.056 (n=2425) | 0.129 vs 0.075 (n=2314) | 0.129 vs 0.104 (n=2192) | 0.129 vs 0.190 (n=2316) |
| (2, 'c_pooled_lr_v1') | 0.148 vs 0.161 (n=4397) | 0.101 vs 0.056 (n=2425) | 0.086 vs 0.075 (n=2314) | 0.116 vs 0.104 (n=2192) | 0.191 vs 0.190 (n=2316) |
| (2, 'v2_long_b0')     | 0.153 vs 0.161 (n=4397) | 0.107 vs 0.056 (n=2425) | 0.089 vs 0.075 (n=2314) | 0.121 vs 0.104 (n=2192) | 0.198 vs 0.190 (n=2316) |
| (2, 'v2_short')       | 0.148 vs 0.161 (n=4397) | 0.099 vs 0.056 (n=2425) | 0.085 vs 0.075 (n=2314) | 0.116 vs 0.104 (n=2192) | 0.191 vs 0.190 (n=2316) |
| (3, 'a_base_rate')    | 0.129 vs 0.160 (n=4279) | 0.129 vs 0.057 (n=2350) | 0.129 vs 0.077 (n=2275) | 0.129 vs 0.105 (n=2144) | 0.129 vs 0.189 (n=2210) |
| (3, 'c_pooled_lr_v1') | 0.147 vs 0.160 (n=4279) | 0.105 vs 0.057 (n=2350) | 0.089 vs 0.077 (n=2275) | 0.117 vs 0.105 (n=2144) | 0.192 vs 0.189 (n=2210) |
| (3, 'v2_long_b0')     | 0.152 vs 0.160 (n=4279) | 0.110 vs 0.057 (n=2350) | 0.091 vs 0.077 (n=2275) | 0.123 vs 0.105 (n=2144) | 0.198 vs 0.189 (n=2210) |
| (3, 'v2_short')       | 0.147 vs 0.160 (n=4279) | 0.103 vs 0.057 (n=2350) | 0.087 vs 0.077 (n=2275) | 0.117 vs 0.105 (n=2144) | 0.191 vs 0.189 (n=2210) |

Paired Δlog loss vs v2_short ×1000 by ex-ante role

|                       | role_sub_exante         | role_mixed_exante       | role_start_exante       |
|:----------------------|:------------------------|:------------------------|:------------------------|
| (1, 'a_base_rate')    | +30.26 [+24.22, +36.36] | +24.82 [+16.44, +33.59] | +58.21 [+44.13, +74.77] |
| (1, 'c_pooled_lr_v1') | +0.28 [-0.75, +1.29]    | -0.07 [-0.57, +0.47]    | +0.12 [-0.12, +0.38]    |
| (1, 'v2_long_b0')     | +2.43 [-0.62, +5.44]    | +3.02 [-0.41, +6.52]    | -7.11 [-10.83, -3.43]   |
| (2, 'a_base_rate')    | +27.44 [+21.47, +33.30] | +25.08 [+15.62, +34.78] | +59.54 [+44.19, +75.58] |
| (2, 'c_pooled_lr_v1') | +0.23 [-0.52, +0.98]    | -0.04 [-0.43, +0.37]    | +0.08 [-0.11, +0.26]    |
| (2, 'v2_long_b0')     | +1.29 [-1.50, +4.18]    | +2.56 [-1.50, +6.42]    | -6.55 [-9.80, -3.08]    |
| (3, 'a_base_rate')    | +26.26 [+19.76, +32.17] | +23.77 [+13.17, +35.19] | +60.39 [+45.01, +76.40] |
| (3, 'c_pooled_lr_v1') | +0.32 [-0.50, +1.16]    | -0.13 [-0.58, +0.35]    | +0.18 [-0.05, +0.42]    |
| (3, 'v2_long_b0')     | +2.10 [-0.97, +5.10]    | +0.83 [-3.91, +5.40]    | -4.65 [-8.21, -0.88]    |

Reliability, h=1, v2_short, starters

| bin       |    n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|-----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 |  762 |    0.037 |      0.033 |    0.022 |    0.048 |
| 0.05–0.10 | 1204 |    0.073 |      0.092 |    0.077 |    0.11  |
| 0.10–0.15 |  775 |    0.124 |      0.154 |    0.13  |    0.181 |
| 0.15–0.20 |  591 |    0.173 |      0.179 |    0.151 |    0.212 |
| 0.20–0.30 |  703 |    0.245 |      0.25  |    0.22  |    0.284 |
| 0.30–0.40 |  309 |    0.344 |      0.333 |    0.283 |    0.388 |
| 0.40–0.60 |  167 |    0.458 |      0.467 |    0.393 |    0.543 |
| 0.60–1.00 |    5 |    0.613 |      1     |    0.566 |    1     |

Reliability, h=1, v2_short, subs

| bin       |   n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 | 734 |    0.037 |      0.026 |    0.017 |    0.04  |
| 0.05–0.10 | 888 |    0.072 |      0.048 |    0.036 |    0.065 |
| 0.10–0.15 | 443 |    0.123 |      0.079 |    0.057 |    0.108 |
| 0.15–0.20 | 218 |    0.173 |      0.073 |    0.046 |    0.116 |
| 0.20–0.30 | 182 |    0.239 |      0.126 |    0.086 |    0.182 |
| 0.30–0.40 |  24 |    0.337 |      0.083 |    0.023 |    0.258 |
| 0.40–0.60 |   4 |    0.444 |      0     |    0     |    0.49  |
| 0.60–1.00 |   0 |  nan     |    nan     |  nan     |  nan     |

Reliability, h=1, v2_long, starters

| bin       |    n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|-----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 |  823 |    0.034 |      0.039 |    0.028 |    0.054 |
| 0.05–0.10 | 1066 |    0.073 |      0.088 |    0.073 |    0.107 |
| 0.10–0.15 |  809 |    0.124 |      0.137 |    0.115 |    0.163 |
| 0.15–0.20 |  568 |    0.173 |      0.185 |    0.155 |    0.219 |
| 0.20–0.30 |  711 |    0.244 |      0.232 |    0.203 |    0.264 |
| 0.30–0.40 |  325 |    0.345 |      0.326 |    0.277 |    0.379 |
| 0.40–0.60 |  210 |    0.465 |      0.51  |    0.442 |    0.576 |
| 0.60–1.00 |    4 |    0.631 |      0.75  |    0.301 |    0.954 |

Reliability, h=1, v2_long, subs

| bin       |   n |   mean_p |   observed |   obs_lo |   obs_hi |
|:----------|----:|---------:|-----------:|---------:|---------:|
| 0.00–0.05 | 669 |    0.034 |      0.022 |    0.014 |    0.037 |
| 0.05–0.10 | 790 |    0.072 |      0.039 |    0.028 |    0.055 |
| 0.10–0.15 | 512 |    0.123 |      0.084 |    0.063 |    0.111 |
| 0.15–0.20 | 244 |    0.172 |      0.086 |    0.057 |    0.128 |
| 0.20–0.30 | 215 |    0.241 |      0.112 |    0.076 |    0.161 |
| 0.30–0.40 |  57 |    0.332 |      0.053 |    0.018 |    0.144 |
| 0.40–0.60 |   6 |    0.449 |      0.167 |    0.03  |    0.564 |
| 0.60–1.00 |   0 |  nan     |    nan     |  nan     |  nan     |

## E4 comparisons — validation 2024-25

Δ = model − reference; negative = the model is better. RL rows: mean over 5 seeds, range of the seed point estimates, and how many seeds' paired 95% CIs lie entirely below / above 0.

| comparison                                 |   h | slice             |   n_rows | Δlog loss ×1000 [95% CI]                               | ΔBrier ×1000 [95% CI]      |
|:-------------------------------------------|----:|:------------------|---------:|:-------------------------------------------------------|:---------------------------|
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | all               |     7009 | mean +2.26; seeds [+1.26, +3.28]; CI<0: 0/5, CI>0: 2/5 | mean +0.455                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | newcomers         |     1227 | mean +2.97; seeds [+1.55, +4.37]; CI<0: 0/5, CI>0: 0/5 | mean +0.678                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_mixed_exante |     2245 | mean +4.24; seeds [+2.52, +6.48]; CI<0: 0/5, CI>0: 3/5 | mean +1.385                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_start_exante |     2428 | mean -1.40; seeds [-3.45, +0.94]; CI<0: 0/5, CI>0: 0/5 | mean -0.801                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | role_sub_exante   |     2336 | mean +4.16; seeds [+2.08, +6.14]; CI<0: 0/5, CI>0: 2/5 | mean +0.869                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | starters          |     4516 | mean +2.89; seeds [+0.99, +4.18]; CI<0: 0/5, CI>0: 2/5 | mean +0.503                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   1 | subs              |     2493 | mean +1.12; seeds [-2.32, +3.75]; CI<0: 0/5, CI>0: 1/5 | mean +0.369                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | all               |     6822 | mean +1.85; seeds [+0.58, +2.79]; CI<0: 0/5, CI>0: 1/5 | mean +0.430                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | newcomers         |     1203 | mean +3.05; seeds [+2.36, +4.52]; CI<0: 0/5, CI>0: 0/5 | mean +0.701                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_mixed_exante |     2192 | mean +4.81; seeds [+3.84, +6.12]; CI<0: 0/5, CI>0: 3/5 | mean +1.306                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_start_exante |     2316 | mean -2.32; seeds [-4.12, -0.24]; CI<0: 1/5, CI>0: 0/5 | mean -0.759                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | role_sub_exante   |     2314 | mean +3.22; seeds [+0.52, +5.49]; CI<0: 0/5, CI>0: 2/5 | mean +0.792                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | starters          |     4397 | mean +1.97; seeds [-0.20, +3.43]; CI<0: 0/5, CI>0: 0/5 | mean +0.341                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   2 | subs              |     2425 | mean +1.63; seeds [-2.80, +4.41]; CI<0: 0/5, CI>0: 1/5 | mean +0.592                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | all               |     6629 | mean +2.07; seeds [+0.81, +3.17]; CI<0: 0/5, CI>0: 1/5 | mean +0.513                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | newcomers         |     1177 | mean +2.59; seeds [+1.85, +3.62]; CI<0: 0/5, CI>0: 0/5 | mean +0.671                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_mixed_exante |     2144 | mean +3.51; seeds [+2.04, +5.72]; CI<0: 0/5, CI>0: 1/5 | mean +1.067                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_start_exante |     2210 | mean -0.82; seeds [-2.04, +1.46]; CI<0: 0/5, CI>0: 0/5 | mean -0.389                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | role_sub_exante   |     2275 | mean +3.52; seeds [+1.84, +5.06]; CI<0: 0/5, CI>0: 2/5 | mean +0.867                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | starters          |     4279 | mean +2.56; seeds [+0.76, +4.26]; CI<0: 0/5, CI>0: 1/5 | mean +0.520                |
| (v) RL frozen vs (ii) v2_short  [HEADLINE] |   3 | subs              |     2350 | mean +1.19; seeds [-3.54, +4.18]; CI<0: 1/5, CI>0: 1/5 | mean +0.501                |
| (vi) RL online vs (ii) v2_short            |   1 | all               |     7009 | mean +2.22; seeds [+1.41, +2.96]; CI<0: 0/5, CI>0: 2/5 | mean +0.504                |
| (vi) RL online vs (ii) v2_short            |   1 | newcomers         |     1227 | mean +2.24; seeds [+0.76, +3.34]; CI<0: 0/5, CI>0: 0/5 | mean +0.535                |
| (vi) RL online vs (ii) v2_short            |   1 | role_mixed_exante |     2245 | mean +4.08; seeds [+2.12, +5.62]; CI<0: 0/5, CI>0: 3/5 | mean +1.366                |
| (vi) RL online vs (ii) v2_short            |   1 | role_start_exante |     2428 | mean -0.92; seeds [-2.40, +0.86]; CI<0: 0/5, CI>0: 0/5 | mean -0.591                |
| (vi) RL online vs (ii) v2_short            |   1 | role_sub_exante   |     2336 | mean +3.70; seeds [+2.31, +4.69]; CI<0: 0/5, CI>0: 0/5 | mean +0.814                |
| (vi) RL online vs (ii) v2_short            |   1 | starters          |     4516 | mean +2.80; seeds [+0.34, +4.04]; CI<0: 0/5, CI>0: 2/5 | mean +0.584                |
| (vi) RL online vs (ii) v2_short            |   1 | subs              |     2493 | mean +1.18; seeds [-1.01, +3.36]; CI<0: 0/5, CI>0: 0/5 | mean +0.360                |
| (vi) RL online vs (ii) v2_short            |   2 | all               |     6822 | mean +2.07; seeds [+1.16, +2.97]; CI<0: 0/5, CI>0: 1/5 | mean +0.523                |
| (vi) RL online vs (ii) v2_short            |   2 | newcomers         |     1203 | mean +2.35; seeds [+0.70, +3.57]; CI<0: 0/5, CI>0: 0/5 | mean +0.544                |
| (vi) RL online vs (ii) v2_short            |   2 | role_mixed_exante |     2192 | mean +4.58; seeds [+2.50, +7.71]; CI<0: 0/5, CI>0: 2/5 | mean +1.286                |
| (vi) RL online vs (ii) v2_short            |   2 | role_start_exante |     2316 | mean -1.13; seeds [-3.05, +0.28]; CI<0: 0/5, CI>0: 0/5 | mean -0.423                |
| (vi) RL online vs (ii) v2_short            |   2 | role_sub_exante   |     2314 | mean +2.89; seeds [+1.55, +4.12]; CI<0: 0/5, CI>0: 0/5 | mean +0.748                |
| (vi) RL online vs (ii) v2_short            |   2 | starters          |     4397 | mean +2.29; seeds [-0.39, +3.66]; CI<0: 0/5, CI>0: 1/5 | mean +0.491                |
| (vi) RL online vs (ii) v2_short            |   2 | subs              |     2425 | mean +1.66; seeds [-0.74, +3.98]; CI<0: 0/5, CI>0: 1/5 | mean +0.583                |
| (vi) RL online vs (ii) v2_short            |   3 | all               |     6629 | mean +2.39; seeds [+1.41, +3.03]; CI<0: 0/5, CI>0: 2/5 | mean +0.627                |
| (vi) RL online vs (ii) v2_short            |   3 | newcomers         |     1177 | mean +1.94; seeds [+0.39, +3.65]; CI<0: 0/5, CI>0: 1/5 | mean +0.538                |
| (vi) RL online vs (ii) v2_short            |   3 | role_mixed_exante |     2144 | mean +2.91; seeds [+0.85, +6.05]; CI<0: 0/5, CI>0: 1/5 | mean +0.914                |
| (vi) RL online vs (ii) v2_short            |   3 | role_start_exante |     2210 | mean +0.89; seeds [-1.50, +2.48]; CI<0: 0/5, CI>0: 0/5 | mean +0.103                |
| (vi) RL online vs (ii) v2_short            |   3 | role_sub_exante   |     2275 | mean +3.36; seeds [+2.00, +4.76]; CI<0: 0/5, CI>0: 0/5 | mean +0.865                |
| (vi) RL online vs (ii) v2_short            |   3 | starters          |     4279 | mean +3.08; seeds [+0.15, +5.11]; CI<0: 0/5, CI>0: 2/5 | mean +0.714                |
| (vi) RL online vs (ii) v2_short            |   3 | subs              |     2350 | mean +1.14; seeds [-0.75, +3.71]; CI<0: 0/5, CI>0: 0/5 | mean +0.469                |
| (v) RL frozen vs (iv) best fixed α         |   1 | all               |     7009 | mean +1.74; seeds [+0.74, +2.75]; CI<0: 0/5, CI>0: 2/5 | mean +0.344                |
| (v) RL frozen vs (iv) best fixed α         |   1 | newcomers         |     1227 | mean +1.11; seeds [-0.30, +2.52]; CI<0: 0/5, CI>0: 0/5 | mean +0.038                |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_mixed_exante |     2245 | mean +1.54; seeds [-0.18, +3.78]; CI<0: 0/5, CI>0: 1/5 | mean +0.498                |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_start_exante |     2428 | mean +1.29; seeds [-0.76, +3.63]; CI<0: 0/5, CI>0: 0/5 | mean +0.126                |
| (v) RL frozen vs (iv) best fixed α         |   1 | role_sub_exante   |     2336 | mean +2.38; seeds [+0.31, +4.37]; CI<0: 0/5, CI>0: 2/5 | mean +0.423                |
| (v) RL frozen vs (iv) best fixed α         |   1 | starters          |     4516 | mean +2.79; seeds [+0.90, +4.08]; CI<0: 0/5, CI>0: 3/5 | mean +0.638                |
| (v) RL frozen vs (iv) best fixed α         |   1 | subs              |     2493 | mean -0.17; seeds [-3.62, +2.46]; CI<0: 1/5, CI>0: 1/5 | mean -0.190                |
| (v) RL frozen vs (iv) best fixed α         |   2 | all               |     6822 | mean +1.87; seeds [+0.60, +2.81]; CI<0: 0/5, CI>0: 3/5 | mean +0.386                |
| (v) RL frozen vs (iv) best fixed α         |   2 | newcomers         |     1203 | mean +1.68; seeds [+0.99, +3.15]; CI<0: 0/5, CI>0: 0/5 | mean +0.208                |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_mixed_exante |     2192 | mean +2.31; seeds [+1.34, +3.62]; CI<0: 0/5, CI>0: 1/5 | mean +0.590                |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_start_exante |     2316 | mean +0.95; seeds [-0.85, +3.04]; CI<0: 0/5, CI>0: 0/5 | mean +0.142                |
| (v) RL frozen vs (iv) best fixed α         |   2 | role_sub_exante   |     2314 | mean +2.39; seeds [-0.32, +4.65]; CI<0: 0/5, CI>0: 3/5 | mean +0.436                |
| (v) RL frozen vs (iv) best fixed α         |   2 | starters          |     4397 | mean +2.67; seeds [+0.50, +4.13]; CI<0: 0/5, CI>0: 4/5 | mean +0.617                |
| (v) RL frozen vs (iv) best fixed α         |   2 | subs              |     2425 | mean +0.44; seeds [-3.99, +3.23]; CI<0: 1/5, CI>0: 1/5 | mean -0.034                |
| (v) RL frozen vs (iv) best fixed α         |   3 | all               |     6629 | mean +1.97; seeds [+0.72, +3.07]; CI<0: 0/5, CI>0: 3/5 | mean +0.395                |
| (v) RL frozen vs (iv) best fixed α         |   3 | newcomers         |     1177 | mean +1.62; seeds [+0.88, +2.65]; CI<0: 0/5, CI>0: 0/5 | mean +0.225                |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_mixed_exante |     2144 | mean +2.20; seeds [+0.74, +4.42]; CI<0: 0/5, CI>0: 1/5 | mean +0.563                |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_start_exante |     2210 | mean +1.52; seeds [+0.30, +3.81]; CI<0: 0/5, CI>0: 0/5 | mean +0.295                |
| (v) RL frozen vs (iv) best fixed α         |   3 | role_sub_exante   |     2275 | mean +2.19; seeds [+0.50, +3.73]; CI<0: 0/5, CI>0: 2/5 | mean +0.333                |
| (v) RL frozen vs (iv) best fixed α         |   3 | starters          |     4279 | mean +2.77; seeds [+0.97, +4.47]; CI<0: 0/5, CI>0: 2/5 | mean +0.627                |
| (v) RL frozen vs (iv) best fixed α         |   3 | subs              |     2350 | mean +0.52; seeds [-4.21, +3.51]; CI<0: 1/5, CI>0: 1/5 | mean -0.028                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | all               |     7009 | mean +2.95; seeds [+1.94, +3.96]; CI<0: 0/5, CI>0: 4/5 | mean +0.727                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | newcomers         |     1227 | mean +2.83; seeds [+1.41, +4.23]; CI<0: 0/5, CI>0: 0/5 | mean +0.653                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_mixed_exante |     2245 | mean +1.22; seeds [-0.51, +3.45]; CI<0: 0/5, CI>0: 0/5 | mean +0.487                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_start_exante |     2428 | mean +5.71; seeds [+3.66, +8.05]; CI<0: 0/5, CI>0: 5/5 | mean +1.540                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | role_sub_exante   |     2336 | mean +1.73; seeds [-0.34, +3.72]; CI<0: 0/5, CI>0: 0/5 | mean +0.113                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | starters          |     4516 | mean +6.75; seeds [+4.86, +8.04]; CI<0: 0/5, CI>0: 5/5 | mean +1.787                |
| (v) RL frozen vs (iii) v2_long b=0         |   1 | subs              |     2493 | mean -3.95; seeds [-7.39, -1.32]; CI<0: 3/5, CI>0: 0/5 | mean -1.193                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | all               |     6822 | mean +2.82; seeds [+1.54, +3.75]; CI<0: 0/5, CI>0: 4/5 | mean +0.680                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | newcomers         |     1203 | mean +3.18; seeds [+2.49, +4.65]; CI<0: 0/5, CI>0: 1/5 | mean +0.749                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_mixed_exante |     2192 | mean +2.25; seeds [+1.29, +3.57]; CI<0: 0/5, CI>0: 0/5 | mean +0.505                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_start_exante |     2316 | mean +4.23; seeds [+2.42, +6.31]; CI<0: 0/5, CI>0: 4/5 | mean +1.310                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | role_sub_exante   |     2314 | mean +1.94; seeds [-0.77, +4.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.214                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | starters          |     4397 | mean +6.12; seeds [+3.95, +7.58]; CI<0: 0/5, CI>0: 5/5 | mean +1.576                |
| (v) RL frozen vs (iii) v2_long b=0         |   2 | subs              |     2425 | mean -3.17; seeds [-7.60, -0.39]; CI<0: 1/5, CI>0: 0/5 | mean -0.945                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | all               |     6629 | mean +2.63; seeds [+1.38, +3.73]; CI<0: 0/5, CI>0: 3/5 | mean +0.592                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | newcomers         |     1177 | mean +2.70; seeds [+1.96, +3.73]; CI<0: 0/5, CI>0: 0/5 | mean +0.678                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_mixed_exante |     2144 | mean +2.68; seeds [+1.21, +4.89]; CI<0: 0/5, CI>0: 0/5 | mean +0.639                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_start_exante |     2210 | mean +3.83; seeds [+2.61, +6.12]; CI<0: 0/5, CI>0: 4/5 | mean +1.115                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | role_sub_exante   |     2275 | mean +1.42; seeds [-0.26, +2.96]; CI<0: 0/5, CI>0: 0/5 | mean +0.040                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | starters          |     4279 | mean +5.81; seeds [+4.01, +7.51]; CI<0: 0/5, CI>0: 5/5 | mean +1.440                |
| (v) RL frozen vs (iii) v2_long b=0         |   3 | subs              |     2350 | mean -3.15; seeds [-7.88, -0.16]; CI<0: 1/5, CI>0: 0/5 | mean -0.952                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | all               |     7009 | mean +2.91; seeds [+2.10, +3.64]; CI<0: 0/5, CI>0: 4/5 | mean +0.776                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | newcomers         |     1227 | mean +2.10; seeds [+0.62, +3.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.510                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_mixed_exante |     2245 | mean +1.05; seeds [-0.90, +2.59]; CI<0: 0/5, CI>0: 0/5 | mean +0.469                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_start_exante |     2428 | mean +6.19; seeds [+4.70, +7.96]; CI<0: 0/5, CI>0: 5/5 | mean +1.750                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | role_sub_exante   |     2336 | mean +1.28; seeds [-0.12, +2.27]; CI<0: 0/5, CI>0: 0/5 | mean +0.059                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | starters          |     4516 | mean +6.66; seeds [+4.20, +7.90]; CI<0: 0/5, CI>0: 5/5 | mean +1.868                |
| (vi) RL online vs (iii) v2_long b=0        |   1 | subs              |     2493 | mean -3.89; seeds [-6.08, -1.71]; CI<0: 4/5, CI>0: 0/5 | mean -1.202                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | all               |     6822 | mean +3.03; seeds [+2.13, +3.93]; CI<0: 0/5, CI>0: 4/5 | mean +0.773                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | newcomers         |     1203 | mean +2.48; seeds [+0.83, +3.70]; CI<0: 0/5, CI>0: 0/5 | mean +0.592                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_mixed_exante |     2192 | mean +2.02; seeds [-0.05, +5.16]; CI<0: 0/5, CI>0: 1/5 | mean +0.486                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_start_exante |     2316 | mean +5.42; seeds [+3.50, +6.83]; CI<0: 0/5, CI>0: 5/5 | mean +1.647                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | role_sub_exante   |     2314 | mean +1.60; seeds [+0.26, +2.83]; CI<0: 0/5, CI>0: 0/5 | mean +0.170                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | starters          |     4397 | mean +6.44; seeds [+3.76, +7.81]; CI<0: 0/5, CI>0: 5/5 | mean +1.725                |
| (vi) RL online vs (iii) v2_long b=0        |   2 | subs              |     2425 | mean -3.14; seeds [-5.54, -0.82]; CI<0: 2/5, CI>0: 0/5 | mean -0.954                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | all               |     6629 | mean +2.95; seeds [+1.97, +3.60]; CI<0: 0/5, CI>0: 3/5 | mean +0.705                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | newcomers         |     1177 | mean +2.05; seeds [+0.50, +3.75]; CI<0: 0/5, CI>0: 1/5 | mean +0.545                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_mixed_exante |     2144 | mean +2.08; seeds [+0.02, +5.22]; CI<0: 0/5, CI>0: 0/5 | mean +0.486                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_start_exante |     2210 | mean +5.54; seeds [+3.16, +7.13]; CI<0: 0/5, CI>0: 5/5 | mean +1.606                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | role_sub_exante   |     2275 | mean +1.26; seeds [-0.10, +2.66]; CI<0: 0/5, CI>0: 0/5 | mean +0.037                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | starters          |     4279 | mean +6.33; seeds [+3.40, +8.37]; CI<0: 0/5, CI>0: 5/5 | mean +1.633                |
| (vi) RL online vs (iii) v2_long b=0        |   3 | subs              |     2350 | mean -3.20; seeds [-5.08, -0.63]; CI<0: 2/5, CI>0: 0/5 | mean -0.984                |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | all               |     7009 | +1.21 [-0.49, +2.92]                                   | +0.383 [-0.080, +0.889]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | newcomers         |     1227 | +1.71 [-1.38, +4.69]                                   | +0.616 [+0.027, +1.230]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_mixed_exante |     2245 | -0.33 [-2.97, +2.49]                                   | -0.010 [-0.721, +0.741]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_start_exante |     2428 | +4.42 [+1.25, +7.66]                                   | +1.414 [+0.392, +2.472]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | role_sub_exante   |     2336 | -0.65 [-2.77, +1.43]                                   | -0.309 [-0.693, +0.071]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | starters          |     4516 | +3.96 [+1.87, +6.01]                                   | +1.149 [+0.524, +1.782]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   1 | subs              |     2493 | -3.78 [-6.09, -1.64]                                   | -1.003 [-1.477, -0.530]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | all               |     6822 | +0.94 [-0.75, +2.61]                                   | +0.294 [-0.154, +0.748]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | newcomers         |     1203 | +1.50 [-1.49, +4.52]                                   | +0.541 [-0.021, +1.112]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_mixed_exante |     2192 | -0.05 [-3.25, +3.43]                                   | -0.085 [-0.861, +0.755]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_start_exante |     2316 | +3.27 [+0.61, +5.81]                                   | +1.168 [+0.213, +2.068]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | role_sub_exante   |     2314 | -0.45 [-2.61, +1.70]                                   | -0.222 [-0.623, +0.193]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | starters          |     4397 | +3.45 [+1.40, +5.43]                                   | +0.959 [+0.363, +1.595]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   2 | subs              |     2425 | -3.61 [-5.94, -1.25]                                   | -0.911 [-1.421, -0.377]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | all               |     6629 | +0.66 [-0.98, +2.35]                                   | +0.197 [-0.236, +0.658]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | newcomers         |     1177 | +1.08 [-2.04, +3.89]                                   | +0.453 [-0.136, +1.039]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_mixed_exante |     2144 | +0.48 [-2.78, +3.86]                                   | +0.077 [-0.661, +0.814]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_start_exante |     2210 | +2.31 [-0.31, +5.10]                                   | +0.819 [-0.157, +1.821]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | role_sub_exante   |     2275 | -0.77 [-2.65, +1.10]                                   | -0.293 [-0.643, +0.061]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | starters          |     4279 | +3.04 [+1.11, +4.92]                                   | +0.813 [+0.217, +1.426]    |
| (iv) best fixed α vs (iii) v2_long b=0     |   3 | subs              |     2350 | -3.67 [-6.09, -1.24]                                   | -0.924 [-1.457, -0.387]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | all               |     7009 | -0.69 [-2.82, +1.56]                                   | -0.272 [-0.939, +0.383]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | newcomers         |     1227 | +0.14 [-1.58, +1.88]                                   | +0.025 [-0.339, +0.411]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_mixed_exante |     2245 | +3.02 [-0.41, +6.52]                                   | +0.897 [+0.048, +1.817]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_start_exante |     2428 | -7.11 [-10.83, -3.43]                                  | -2.341 [-3.604, -1.053]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | role_sub_exante   |     2336 | +2.43 [-0.62, +5.44]                                   | +0.755 [+0.114, +1.418]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | starters          |     4516 | -3.86 [-6.87, -0.93]                                   | -1.284 [-2.151, -0.434]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   1 | subs              |     2493 | +5.07 [+2.75, +7.52]                                   | +1.562 [+1.005, +2.135]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | all               |     6822 | -0.97 [-3.09, +1.25]                                   | -0.249 [-0.834, +0.339]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | newcomers         |     1203 | -0.13 [-1.57, +1.30]                                   | -0.048 [-0.379, +0.247]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_mixed_exante |     2192 | +2.56 [-1.50, +6.42]                                   | +0.800 [-0.236, +1.773]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_start_exante |     2316 | -6.55 [-9.80, -3.08]                                   | -2.070 [-3.194, -0.830]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | role_sub_exante   |     2314 | +1.29 [-1.50, +4.18]                                   | +0.578 [+0.039, +1.121]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | starters          |     4397 | -4.15 [-7.14, -1.09]                                   | -1.235 [-2.034, -0.389]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   2 | subs              |     2425 | +4.80 [+2.32, +7.16]                                   | +1.537 [+0.997, +2.048]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | all               |     6629 | -0.56 [-3.04, +2.08]                                   | -0.079 [-0.699, +0.570]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | newcomers         |     1177 | -0.11 [-1.65, +1.45]                                   | -0.007 [-0.353, +0.313]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_mixed_exante |     2144 | +0.83 [-3.91, +5.40]                                   | +0.428 [-0.678, +1.512]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_start_exante |     2210 | -4.65 [-8.21, -0.88]                                   | -1.503 [-2.534, -0.369]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | role_sub_exante   |     2275 | +2.10 [-0.97, +5.10]                                   | +0.828 [+0.228, +1.421]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | starters          |     4279 | -3.26 [-6.49, +0.22]                                   | -0.920 [-1.729, -0.087]    |
| (iii) v2_long b=0 vs (ii) v2_short         |   3 | subs              |     2350 | +4.34 [+1.72, +7.00]                                   | +1.453 [+0.865, +2.037]    |
| (ii) v2_short vs (i) base rate             |   1 | all               |     7009 | -38.20 [-44.74, -31.70]                                | -9.155 [-11.209, -7.235]   |
| (ii) v2_short vs (i) base rate             |   1 | newcomers         |     1227 | -32.94 [-43.60, -21.89]                                | -5.973 [-8.331, -3.559]    |
| (ii) v2_short vs (i) base rate             |   1 | role_mixed_exante |     2245 | -24.82 [-33.59, -16.44]                                | -4.362 [-6.734, -2.161]    |
| (ii) v2_short vs (i) base rate             |   1 | role_start_exante |     2428 | -58.21 [-74.77, -44.13]                                | -17.195 [-22.791, -12.361] |
| (ii) v2_short vs (i) base rate             |   1 | role_sub_exante   |     2336 | -30.26 [-36.36, -24.22]                                | -5.404 [-6.644, -4.203]    |
| (ii) v2_short vs (i) base rate             |   1 | starters          |     4516 | -45.40 [-54.15, -36.29]                                | -12.605 [-15.570, -9.777]  |
| (ii) v2_short vs (i) base rate             |   1 | subs              |     2493 | -25.15 [-31.07, -19.05]                                | -2.904 [-4.115, -1.595]    |
| (ii) v2_short vs (i) base rate             |   2 | all               |     6822 | -37.58 [-44.16, -30.64]                                | -9.123 [-11.116, -7.089]   |
| (ii) v2_short vs (i) base rate             |   2 | newcomers         |     1203 | -31.91 [-43.79, -20.40]                                | -5.906 [-8.400, -3.481]    |
| (ii) v2_short vs (i) base rate             |   2 | role_mixed_exante |     2192 | -25.08 [-34.78, -15.62]                                | -5.016 [-7.747, -2.410]    |
| (ii) v2_short vs (i) base rate             |   2 | role_start_exante |     2316 | -59.54 [-75.58, -44.19]                                | -17.469 [-23.069, -12.484] |
| (ii) v2_short vs (i) base rate             |   2 | role_sub_exante   |     2314 | -27.44 [-33.30, -21.47]                                | -4.659 [-5.861, -3.491]    |
| (ii) v2_short vs (i) base rate             |   2 | starters          |     4397 | -45.76 [-55.17, -36.55]                                | -12.872 [-15.955, -9.881]  |
| (ii) v2_short vs (i) base rate             |   2 | subs              |     2425 | -22.75 [-29.16, -16.47]                                | -2.324 [-3.657, -1.038]    |
| (ii) v2_short vs (i) base rate             |   3 | all               |     6629 | -36.83 [-43.76, -29.93]                                | -8.906 [-11.124, -6.853]   |
| (ii) v2_short vs (i) base rate             |   3 | newcomers         |     1177 | -31.82 [-44.29, -19.71]                                | -5.794 [-8.330, -3.369]    |
| (ii) v2_short vs (i) base rate             |   3 | role_mixed_exante |     2144 | -23.77 [-35.19, -13.17]                                | -4.570 [-7.593, -1.802]    |
| (ii) v2_short vs (i) base rate             |   3 | role_start_exante |     2210 | -60.39 [-76.40, -45.01]                                | -17.696 [-23.348, -12.469] |
| (ii) v2_short vs (i) base rate             |   3 | role_sub_exante   |     2275 | -26.26 [-32.17, -19.76]                                | -4.453 [-5.686, -3.126]    |
| (ii) v2_short vs (i) base rate             |   3 | starters          |     4279 | -46.82 [-56.34, -37.15]                                | -13.091 [-16.305, -10.081] |
| (ii) v2_short vs (i) base rate             |   3 | subs              |     2350 | -18.64 [-24.90, -11.97]                                | -1.285 [-2.732, +0.138]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | all               |     7009 | +0.11 [-0.25, +0.49]                                   | +0.064 [-0.026, +0.151]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | newcomers         |     1227 | +0.26 [-0.39, +0.95]                                   | +0.074 [-0.046, +0.204]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_mixed_exante |     2245 | -0.07 [-0.57, +0.47]                                   | +0.027 [-0.112, +0.177]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_start_exante |     2428 | +0.12 [-0.12, +0.38]                                   | +0.073 [-0.024, +0.174]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | role_sub_exante   |     2336 | +0.28 [-0.75, +1.29]                                   | +0.091 [-0.135, +0.309]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | starters          |     4516 | -0.14 [-0.60, +0.33]                                   | -0.032 [-0.144, +0.088]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   1 | subs              |     2493 | +0.57 [-0.13, +1.36]                                   | +0.239 [+0.095, +0.395]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | all               |     6822 | +0.09 [-0.17, +0.33]                                   | +0.044 [-0.013, +0.101]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | newcomers         |     1203 | +0.27 [-0.24, +0.83]                                   | +0.055 [-0.034, +0.154]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_mixed_exante |     2192 | -0.04 [-0.43, +0.37]                                   | +0.010 [-0.102, +0.135]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_start_exante |     2316 | +0.08 [-0.11, +0.26]                                   | +0.038 [-0.035, +0.103]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | role_sub_exante   |     2314 | +0.23 [-0.52, +0.98]                                   | +0.081 [-0.086, +0.249]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | starters          |     4397 | -0.15 [-0.46, +0.18]                                   | -0.048 [-0.122, +0.036]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   2 | subs              |     2425 | +0.53 [+0.02, +1.05]                                   | +0.209 [+0.097, +0.320]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | all               |     6629 | +0.13 [-0.19, +0.43]                                   | +0.060 [-0.011, +0.129]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | newcomers         |     1177 | +0.37 [-0.27, +0.99]                                   | +0.085 [-0.033, +0.213]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_mixed_exante |     2144 | -0.13 [-0.58, +0.35]                                   | -0.006 [-0.137, +0.135]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_start_exante |     2210 | +0.18 [-0.05, +0.42]                                   | +0.079 [-0.001, +0.160]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | role_sub_exante   |     2275 | +0.32 [-0.50, +1.16]                                   | +0.105 [-0.078, +0.293]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | starters          |     4279 | -0.26 [-0.66, +0.18]                                   | -0.071 [-0.163, +0.030]    |
| Phase 1 (c) v1 vs (ii) v2_short            |   3 | subs              |     2350 | +0.83 [+0.19, +1.45]                                   | +0.299 [+0.161, +0.439]    |

### Per-seed paired CIs, RL frozen vs v2_short (all players, Δlog loss ×1000)

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +1.99 [-0.33, +4.60] | +2.15 [-0.15, +4.73] | +2.14 [-0.34, +4.65] |
| v2_long_rl_frozen_s1 | +1.97 [-0.09, +4.29] | +1.44 [-0.78, +3.91] | +1.97 [-0.68, +4.68] |
| v2_long_rl_frozen_s2 | +3.28 [+0.50, +6.05] | +2.29 [-0.44, +5.13] | +2.25 [-1.10, +5.39] |
| v2_long_rl_frozen_s3 | +1.26 [-1.48, +3.97] | +0.58 [-1.89, +3.12] | +0.81 [-1.69, +3.16] |
| v2_long_rl_frozen_s4 | +2.80 [+0.25, +5.60] | +2.79 [+0.13, +5.75] | +3.17 [+0.16, +6.07] |

### Per-seed paired CIs, RL online vs v2_short

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_online_s0 | +1.41 [-0.84, +3.89] | +1.16 [-1.04, +3.57] | +1.41 [-0.98, +3.95] |
| v2_long_rl_online_s1 | +1.79 [-0.59, +4.31] | +1.88 [-0.50, +4.47] | +2.21 [-0.63, +4.93] |
| v2_long_rl_online_s2 | +2.96 [+0.26, +5.88] | +2.22 [-0.55, +4.92] | +2.31 [-1.19, +5.56] |
| v2_long_rl_online_s3 | +2.10 [-0.76, +4.96] | +2.10 [-0.68, +5.28] | +3.03 [+0.15, +5.90] |
| v2_long_rl_online_s4 | +2.85 [+0.54, +5.37] | +2.97 [+0.42, +5.85] | +2.98 [+0.13, +5.76] |

### Per-seed paired CIs, RL frozen vs v2_long b=0

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +2.67 [+0.93, +4.46] | +3.11 [+1.22, +5.01] | +2.70 [+0.60, +4.77] |
| v2_long_rl_frozen_s1 | +2.66 [+0.36, +5.15] | +2.41 [+0.50, +4.65] | +2.54 [+0.74, +4.51] |
| v2_long_rl_frozen_s2 | +3.96 [+1.03, +6.88] | +3.26 [+0.58, +5.98] | +2.82 [-0.17, +5.92] |
| v2_long_rl_frozen_s3 | +1.94 [-0.63, +4.58] | +1.54 [-0.91, +3.97] | +1.38 [-1.03, +3.68] |
| v2_long_rl_frozen_s4 | +3.49 [+1.14, +5.80] | +3.75 [+1.26, +6.41] | +3.73 [+0.91, +6.63] |

### Per-seed paired CIs, RL frozen vs best fixed α

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| v2_long_rl_frozen_s0 | +1.46 [-0.44, +3.47] | +2.17 [+0.40, +3.96] | +2.04 [+0.22, +3.97] |
| v2_long_rl_frozen_s1 | +1.45 [-0.52, +3.38] | +1.47 [-0.32, +3.21] | +1.87 [+0.33, +3.47] |
| v2_long_rl_frozen_s2 | +2.75 [+0.82, +4.85] | +2.32 [+0.46, +4.22] | +2.15 [-0.06, +4.45] |
| v2_long_rl_frozen_s3 | +0.74 [-1.29, +2.73] | +0.60 [-1.31, +2.62] | +0.72 [-1.27, +2.81] |
| v2_long_rl_frozen_s4 | +2.28 [+0.91, +3.77] | +2.81 [+1.27, +4.38] | +3.07 [+1.28, +4.80] |

### Absolute metrics (all players)

| model                  |   h |    n | log loss                |   Brier |   mean p |   rate |    ECE |
|:-----------------------|----:|-----:|:------------------------|--------:|---------:|-------:|-------:|
| a_base_rate            |   1 | 7009 | 0.3727 [0.3612, 0.3844] |  0.1078 |    0.129 |  0.123 | 0.006  |
| c_pooled_lr_v1         |   1 | 7009 | 0.3346 [0.3227, 0.3466] |  0.0987 |    0.131 |  0.123 | 0.0117 |
| v2_long_b0             |   1 | 7009 | 0.3338 [0.3226, 0.3452] |  0.0984 |    0.135 |  0.123 | 0.0148 |
| v2_long_fixed_a0.05_w3 |   1 | 7009 | 0.3350 [0.3228, 0.3474] |  0.0987 |    0.127 |  0.123 | 0.0137 |
| v2_long_rl_frozen_s0   |   1 | 7009 | 0.3365 [0.3244, 0.3486] |  0.0989 |    0.123 |  0.123 | 0.0148 |
| v2_long_rl_frozen_s1   |   1 | 7009 | 0.3365 [0.3244, 0.3488] |  0.0992 |    0.13  |  0.123 | 0.0156 |
| v2_long_rl_frozen_s2   |   1 | 7009 | 0.3378 [0.3252, 0.3509] |  0.0994 |    0.121 |  0.123 | 0.0137 |
| v2_long_rl_frozen_s3   |   1 | 7009 | 0.3358 [0.3229, 0.3484] |  0.0987 |    0.115 |  0.123 | 0.014  |
| v2_long_rl_frozen_s4   |   1 | 7009 | 0.3373 [0.3248, 0.3502] |  0.0992 |    0.123 |  0.123 | 0.0167 |
| v2_long_rl_online_s0   |   1 | 7009 | 0.3359 [0.3238, 0.3481] |  0.0989 |    0.126 |  0.123 | 0.0126 |
| v2_long_rl_online_s1   |   1 | 7009 | 0.3363 [0.3242, 0.3488] |  0.0991 |    0.128 |  0.123 | 0.0165 |
| v2_long_rl_online_s2   |   1 | 7009 | 0.3375 [0.3247, 0.3503] |  0.0993 |    0.121 |  0.123 | 0.0127 |
| v2_long_rl_online_s3   |   1 | 7009 | 0.3366 [0.3235, 0.3498] |  0.0991 |    0.119 |  0.123 | 0.0156 |
| v2_long_rl_online_s4   |   1 | 7009 | 0.3374 [0.3249, 0.3503] |  0.0993 |    0.123 |  0.123 | 0.017  |
| v2_short               |   1 | 7009 | 0.3345 [0.3227, 0.3465] |  0.0986 |    0.13  |  0.123 | 0.009  |
| a_base_rate            |   2 | 6822 | 0.3738 [0.3627, 0.3853] |  0.1082 |    0.129 |  0.123 | 0.0055 |
| c_pooled_lr_v1         |   2 | 6822 | 0.3363 [0.3245, 0.3484] |  0.0991 |    0.131 |  0.123 | 0.0107 |
| v2_long_b0             |   2 | 6822 | 0.3353 [0.3241, 0.3466] |  0.0988 |    0.136 |  0.123 | 0.0143 |
| v2_long_fixed_a0.05_w3 |   2 | 6822 | 0.3362 [0.3241, 0.3484] |  0.0991 |    0.128 |  0.123 | 0.0111 |
| v2_long_rl_frozen_s0   |   2 | 6822 | 0.3384 [0.3260, 0.3511] |  0.0995 |    0.124 |  0.123 | 0.0164 |
| v2_long_rl_frozen_s1   |   2 | 6822 | 0.3377 [0.3257, 0.3502] |  0.0996 |    0.131 |  0.123 | 0.0126 |
| v2_long_rl_frozen_s2   |   2 | 6822 | 0.3385 [0.3258, 0.3514] |  0.0997 |    0.122 |  0.123 | 0.0118 |
| v2_long_rl_frozen_s3   |   2 | 6822 | 0.3368 [0.3247, 0.3495] |  0.0991 |    0.116 |  0.123 | 0.0124 |
| v2_long_rl_frozen_s4   |   2 | 6822 | 0.3390 [0.3265, 0.3520] |  0.0997 |    0.124 |  0.123 | 0.0168 |
| v2_long_rl_online_s0   |   2 | 6822 | 0.3374 [0.3251, 0.3500] |  0.0993 |    0.127 |  0.123 | 0.0139 |
| v2_long_rl_online_s1   |   2 | 6822 | 0.3381 [0.3261, 0.3507] |  0.0997 |    0.129 |  0.123 | 0.0149 |
| v2_long_rl_online_s2   |   2 | 6822 | 0.3385 [0.3256, 0.3515] |  0.0996 |    0.122 |  0.123 | 0.0119 |
| v2_long_rl_online_s3   |   2 | 6822 | 0.3383 [0.3257, 0.3516] |  0.0996 |    0.12  |  0.123 | 0.0143 |
| v2_long_rl_online_s4   |   2 | 6822 | 0.3392 [0.3268, 0.3521] |  0.0999 |    0.124 |  0.123 | 0.0169 |
| v2_short               |   2 | 6822 | 0.3363 [0.3244, 0.3483] |  0.0991 |    0.131 |  0.123 | 0.0102 |
| a_base_rate            |   3 | 6629 | 0.3735 [0.3610, 0.3850] |  0.1081 |    0.129 |  0.123 | 0.0056 |
| c_pooled_lr_v1         |   3 | 6629 | 0.3368 [0.3235, 0.3500] |  0.0992 |    0.132 |  0.123 | 0.0101 |
| v2_long_b0             |   3 | 6629 | 0.3361 [0.3236, 0.3484] |  0.0991 |    0.137 |  0.123 | 0.0146 |
| v2_long_fixed_a0.05_w3 |   3 | 6629 | 0.3368 [0.3233, 0.3499] |  0.0993 |    0.129 |  0.123 | 0.0152 |
| v2_long_rl_frozen_s0   |   3 | 6629 | 0.3388 [0.3248, 0.3525] |  0.0996 |    0.125 |  0.123 | 0.0178 |
| v2_long_rl_frozen_s1   |   3 | 6629 | 0.3386 [0.3255, 0.3517] |  0.0999 |    0.132 |  0.123 | 0.0142 |
| v2_long_rl_frozen_s2   |   3 | 6629 | 0.3389 [0.3249, 0.3535] |  0.0998 |    0.123 |  0.123 | 0.0135 |
| v2_long_rl_frozen_s3   |   3 | 6629 | 0.3375 [0.3239, 0.3506] |  0.0992 |    0.118 |  0.123 | 0.0154 |
| v2_long_rl_frozen_s4   |   3 | 6629 | 0.3398 [0.3255, 0.3540] |  0.0999 |    0.125 |  0.123 | 0.0204 |
| v2_long_rl_online_s0   |   3 | 6629 | 0.3381 [0.3244, 0.3516] |  0.0995 |    0.128 |  0.123 | 0.0158 |
| v2_long_rl_online_s1   |   3 | 6629 | 0.3389 [0.3252, 0.3525] |  0.0999 |    0.13  |  0.123 | 0.0149 |
| v2_long_rl_online_s2   |   3 | 6629 | 0.3390 [0.3248, 0.3534] |  0.0998 |    0.123 |  0.123 | 0.0134 |
| v2_long_rl_online_s3   |   3 | 6629 | 0.3397 [0.3257, 0.3535] |  0.0999 |    0.121 |  0.123 | 0.0199 |
| v2_long_rl_online_s4   |   3 | 6629 | 0.3396 [0.3257, 0.3534] |  0.1    |    0.125 |  0.123 | 0.0182 |
| v2_short               |   3 | 6629 | 0.3367 [0.3234, 0.3498] |  0.0992 |    0.131 |  0.123 | 0.0094 |

### Action distribution in the evaluation season (share of decisions)

|              |   α=0 |   α=0.05 |   α=0.1 |   α=0.2 |   α=0.4 |
|:-------------|------:|---------:|--------:|--------:|--------:|
| rl_frozen_s0 | 0.459 |    0.209 |   0.094 |   0.104 |   0.134 |
| rl_online_s0 | 0.46  |    0.225 |   0.095 |   0.114 |   0.106 |
| rl_frozen_s1 | 0.476 |    0.21  |   0.134 |   0.102 |   0.078 |
| rl_online_s1 | 0.44  |    0.175 |   0.199 |   0.11  |   0.076 |
| rl_frozen_s2 | 0.329 |    0.274 |   0.17  |   0.137 |   0.09  |
| rl_online_s2 | 0.34  |    0.243 |   0.181 |   0.16  |   0.076 |
| rl_frozen_s3 | 0.461 |    0.21  |   0.182 |   0.116 |   0.032 |
| rl_online_s3 | 0.415 |    0.194 |   0.187 |   0.124 |   0.08  |
| rl_frozen_s4 | 0.334 |    0.184 |   0.204 |   0.154 |   0.124 |
| rl_online_s4 | 0.304 |    0.22  |   0.184 |   0.154 |   0.138 |
