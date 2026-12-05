# Featured 20 — 2026-27 slice report

Frozen list: `data/featured/featured20.csv` (frozen 2026-12-05T08:04Z, pageview window 2026-08-01..2026-11-29). Selected by popularity, not outcomes. Small, caveated slice (D6): models train and are judged on all MID/FWD.

This re-slices predictions already scored by the Phase 2c 2026-27 checks; nothing is refit and no row is newly scored. Reference = (iii) v2_long b=0, the supervised model. Negative Δ = better than it. CIs are gameweek-cluster bootstraps: **with only 2 gameweeks (GW12–13) the CIs are not meaningful**; the combined GW1–13 block (13 gameweeks) is the one to read.

Note: the published GW12 forecast came from the D14 card and GW13 onwards from D15. These rows are backtests of each configuration on every GW, not the archive rows.

Featured 20, live configuration, h = 1, GW1–13: 213 appearances, 49 with a goal, 37.9 expected (sum of p).

| block               |   h | slice      |    n |   GWs | model                        |   rate |   mean_p | Δlog loss ×1000 vs v2_long b=0 [95% CI]   |   log loss |
|:--------------------|----:|:-----------|-----:|------:|:-----------------------------|-------:|---------:|:------------------------------------------|-----------:|
| GW12–13 (untouched) |   1 | all        |  376 |     2 | (i) base rate                |  0.109 |    0.124 | +27.17 [+16.52, +37.59]                   |     0.3455 |
| GW12–13 (untouched) |   1 | all        |  376 |     2 | (ii) v2_short                |  0.109 |    0.112 | +1.17 [+0.27, +2.04]                      |     0.3195 |
| GW12–13 (untouched) |   1 | all        |  376 |     2 | D14 live (E4 seed 0)         |  0.109 |    0.099 | +4.35 [-1.97, +10.53]                     |     0.3227 |
| GW12–13 (untouched) |   1 | all        |  376 |     2 | D15 live (Phase 2c C seed 0) |  0.109 |    0.11  | -0.45 [-0.45, -0.44]                      |     0.3179 |
| GW12–13 (untouched) |   2 | all        |  376 |     2 | (i) base rate                |  0.109 |    0.124 | +26.07 [+16.44, +35.50]                   |     0.3456 |
| GW12–13 (untouched) |   2 | all        |  376 |     2 | (ii) v2_short                |  0.109 |    0.11  | +5.68 [+4.47, +6.87]                      |     0.3252 |
| GW12–13 (untouched) |   2 | all        |  376 |     2 | D14 live (E4 seed 0)         |  0.109 |    0.099 | +7.96 [+3.56, +12.27]                     |     0.3275 |
| GW12–13 (untouched) |   2 | all        |  376 |     2 | D15 live (Phase 2c C seed 0) |  0.109 |    0.109 | -0.18 [-0.37, +0.01]                      |     0.3193 |
| GW12–13 (untouched) |   3 | all        |  376 |     2 | (i) base rate                |  0.109 |    0.124 | +24.82 [+16.20, +33.26]                   |     0.3455 |
| GW12–13 (untouched) |   3 | all        |  376 |     2 | (ii) v2_short                |  0.109 |    0.108 | +5.74 [+4.14, +7.37]                      |     0.3265 |
| GW12–13 (untouched) |   3 | all        |  376 |     2 | D14 live (E4 seed 0)         |  0.109 |    0.097 | +8.92 [+5.56, +12.22]                     |     0.3297 |
| GW12–13 (untouched) |   3 | all        |  376 |     2 | D15 live (Phase 2c C seed 0) |  0.109 |    0.107 | +0.03 [-0.08, +0.14]                      |     0.3208 |
| GW12–13 (untouched) |   1 | featured20 |   31 |     2 | (i) base rate                |  0.161 |    0.124 | +12.18 [-7.80, +30.91]                    |     0.4479 |
| GW12–13 (untouched) |   1 | featured20 |   31 |     2 | (ii) v2_short                |  0.161 |    0.188 | +11.13 [+8.43, +14.01]                    |     0.4468 |
| GW12–13 (untouched) |   1 | featured20 |   31 |     2 | D14 live (E4 seed 0)         |  0.161 |    0.182 | +5.83 [-12.70, +25.58]                    |     0.4415 |
| GW12–13 (untouched) |   1 | featured20 |   31 |     2 | D15 live (Phase 2c C seed 0) |  0.161 |    0.19  | -1.96 [-2.05, -1.88]                      |     0.4337 |
| GW12–13 (untouched) |   2 | featured20 |   31 |     2 | (i) base rate                |  0.161 |    0.124 | +10.25 [-1.12, +20.91]                    |     0.4477 |
| GW12–13 (untouched) |   2 | featured20 |   31 |     2 | (ii) v2_short                |  0.161 |    0.185 | +7.29 [+6.76, +7.86]                      |     0.4448 |
| GW12–13 (untouched) |   2 | featured20 |   31 |     2 | D14 live (E4 seed 0)         |  0.161 |    0.182 | +19.26 [+14.11, +24.76]                   |     0.4568 |
| GW12–13 (untouched) |   2 | featured20 |   31 |     2 | D15 live (Phase 2c C seed 0) |  0.161 |    0.188 | -1.78 [-1.82, -1.75]                      |     0.4357 |
| GW12–13 (untouched) |   3 | featured20 |   31 |     2 | (i) base rate                |  0.161 |    0.124 | +11.85 [+5.25, +18.05]                    |     0.4478 |
| GW12–13 (untouched) |   3 | featured20 |   31 |     2 | (ii) v2_short                |  0.161 |    0.179 | +8.09 [-0.56, +17.32]                     |     0.444  |
| GW12–13 (untouched) |   3 | featured20 |   31 |     2 | D14 live (E4 seed 0)         |  0.161 |    0.177 | +16.45 [+13.97, +19.10]                   |     0.4524 |
| GW12–13 (untouched) |   3 | featured20 |   31 |     2 | D15 live (Phase 2c C seed 0) |  0.161 |    0.183 | -1.49 [-1.52, -1.46]                      |     0.4344 |
| GW1–11 (seen once)  |   1 | all        | 2022 |    11 | (i) base rate                |  0.114 |    0.124 | +28.39 [+20.59, +36.16]                   |     0.3547 |
| GW1–11 (seen once)  |   1 | all        | 2022 |    11 | (ii) v2_short                |  0.114 |    0.109 | -1.00 [-5.49, +3.69]                      |     0.3253 |
| GW1–11 (seen once)  |   1 | all        | 2022 |    11 | D14 live (E4 seed 0)         |  0.114 |    0.104 | -0.47 [-2.98, +1.84]                      |     0.3259 |
| GW1–11 (seen once)  |   1 | all        | 2022 |    11 | D15 live (Phase 2c C seed 0) |  0.114 |    0.11  | -0.03 [-0.10, +0.04]                      |     0.3263 |
| GW1–11 (seen once)  |   2 | all        | 1840 |    10 | (i) base rate                |  0.113 |    0.124 | +28.74 [+21.47, +36.22]                   |     0.3534 |
| GW1–11 (seen once)  |   2 | all        | 1840 |    10 | (ii) v2_short                |  0.113 |    0.109 | +1.13 [-3.49, +5.60]                      |     0.3258 |
| GW1–11 (seen once)  |   2 | all        | 1840 |    10 | D14 live (E4 seed 0)         |  0.113 |    0.105 | -1.07 [-3.77, +1.54]                      |     0.3236 |
| GW1–11 (seen once)  |   2 | all        | 1840 |    10 | D15 live (Phase 2c C seed 0) |  0.113 |    0.111 | -0.02 [-0.08, +0.05]                      |     0.3246 |
| GW1–11 (seen once)  |   3 | all        | 1660 |     9 | (i) base rate                |  0.111 |    0.124 | +26.77 [+18.10, +35.75]                   |     0.3503 |
| GW1–11 (seen once)  |   3 | all        | 1660 |     9 | (ii) v2_short                |  0.111 |    0.109 | -0.10 [-4.85, +5.19]                      |     0.3234 |
| GW1–11 (seen once)  |   3 | all        | 1660 |     9 | D14 live (E4 seed 0)         |  0.111 |    0.106 | -0.99 [-2.70, +0.69]                      |     0.3225 |
| GW1–11 (seen once)  |   3 | all        | 1660 |     9 | D15 live (Phase 2c C seed 0) |  0.111 |    0.111 | -0.01 [-0.08, +0.06]                      |     0.3235 |
| GW1–11 (seen once)  |   1 | featured20 |  182 |    11 | (i) base rate                |  0.242 |    0.124 | +77.95 [+20.51, +130.45]                  |     0.6055 |
| GW1–11 (seen once)  |   1 | featured20 |  182 |    11 | (ii) v2_short                |  0.242 |    0.166 | +11.04 [-2.70, +26.20]                    |     0.5386 |
| GW1–11 (seen once)  |   1 | featured20 |  182 |    11 | D14 live (E4 seed 0)         |  0.242 |    0.176 | -3.36 [-11.84, +3.96]                     |     0.5242 |
| GW1–11 (seen once)  |   1 | featured20 |  182 |    11 | D15 live (Phase 2c C seed 0) |  0.242 |    0.176 | +0.24 [-0.38, +0.84]                      |     0.5278 |
| GW1–11 (seen once)  |   2 | featured20 |  167 |    10 | (i) base rate                |  0.24  |    0.124 | +79.79 [+24.37, +132.60]                  |     0.6007 |
| GW1–11 (seen once)  |   2 | featured20 |  167 |    10 | (ii) v2_short                |  0.24  |    0.164 | +17.52 [+1.01, +39.61]                    |     0.5385 |
| GW1–11 (seen once)  |   2 | featured20 |  167 |    10 | D14 live (E4 seed 0)         |  0.24  |    0.176 | -7.85 [-17.19, +1.21]                     |     0.5131 |
| GW1–11 (seen once)  |   2 | featured20 |  167 |    10 | D15 live (Phase 2c C seed 0) |  0.24  |    0.176 | +0.41 [-0.26, +1.02]                      |     0.5214 |
| GW1–11 (seen once)  |   3 | featured20 |  153 |     9 | (i) base rate                |  0.216 |    0.124 | +61.70 [+5.73, +110.44]                   |     0.5543 |
| GW1–11 (seen once)  |   3 | featured20 |  153 |     9 | (ii) v2_short                |  0.216 |    0.164 | +9.98 [-6.10, +27.29]                     |     0.5025 |
| GW1–11 (seen once)  |   3 | featured20 |  153 |     9 | D14 live (E4 seed 0)         |  0.216 |    0.177 | -7.99 [-14.42, -1.66]                     |     0.4846 |
| GW1–11 (seen once)  |   3 | featured20 |  153 |     9 | D15 live (Phase 2c C seed 0) |  0.216 |    0.177 | +0.59 [-0.07, +1.25]                      |     0.4931 |
| GW1–13 combined     |   1 | all        | 2398 |    13 | (i) base rate                |  0.113 |    0.124 | +28.20 [+20.85, +35.40]                   |     0.3533 |
| GW1–13 combined     |   1 | all        | 2398 |    13 | (ii) v2_short                |  0.113 |    0.109 | -0.66 [-4.46, +3.46]                      |     0.3244 |
| GW1–13 combined     |   1 | all        | 2398 |    13 | D14 live (E4 seed 0)         |  0.113 |    0.103 | +0.28 [-2.41, +2.82]                      |     0.3254 |
| GW1–13 combined     |   1 | all        | 2398 |    13 | D15 live (Phase 2c C seed 0) |  0.113 |    0.11  | -0.09 [-0.20, -0.00]                      |     0.325  |
| GW1–13 combined     |   2 | all        | 2216 |    12 | (i) base rate                |  0.112 |    0.124 | +28.29 [+22.05, +34.91]                   |     0.3521 |
| GW1–13 combined     |   2 | all        | 2216 |    12 | (ii) v2_short                |  0.112 |    0.109 | +1.91 [-2.00, +5.65]                      |     0.3257 |
| GW1–13 combined     |   2 | all        | 2216 |    12 | D14 live (E4 seed 0)         |  0.112 |    0.104 | +0.46 [-2.53, +3.62]                      |     0.3242 |
| GW1–13 combined     |   2 | all        | 2216 |    12 | D15 live (Phase 2c C seed 0) |  0.112 |    0.11  | -0.04 [-0.12, +0.03]                      |     0.3237 |
| GW1–13 combined     |   3 | all        | 2036 |    11 | (i) base rate                |  0.111 |    0.124 | +26.41 [+18.83, +34.06]                   |     0.3494 |
| GW1–13 combined     |   3 | all        | 2036 |    11 | (ii) v2_short                |  0.111 |    0.109 | +0.98 [-3.36, +5.18]                      |     0.3239 |
| GW1–13 combined     |   3 | all        | 2036 |    11 | D14 live (E4 seed 0)         |  0.111 |    0.104 | +0.84 [-1.78, +3.71]                      |     0.3238 |
| GW1–13 combined     |   3 | all        | 2036 |    11 | D15 live (Phase 2c C seed 0) |  0.111 |    0.11  | -0.01 [-0.07, +0.06]                      |     0.323  |
| GW1–13 combined     |   1 | featured20 |  213 |    13 | (i) base rate                |  0.23  |    0.124 | +68.38 [+20.30, +114.58]                  |     0.5825 |
| GW1–13 combined     |   1 | featured20 |  213 |    13 | (ii) v2_short                |  0.23  |    0.169 | +11.05 [-0.96, +25.07]                    |     0.5252 |
| GW1–13 combined     |   1 | featured20 |  213 |    13 | D14 live (E4 seed 0)         |  0.23  |    0.176 | -2.02 [-10.07, +5.80]                     |     0.5121 |
| GW1–13 combined     |   1 | featured20 |  213 |    13 | D15 live (Phase 2c C seed 0) |  0.23  |    0.178 | -0.08 [-0.71, +0.59]                      |     0.5141 |
| GW1–13 combined     |   2 | featured20 |  198 |    12 | (i) base rate                |  0.227 |    0.124 | +68.90 [+20.15, +113.69]                  |     0.5768 |
| GW1–13 combined     |   2 | featured20 |  198 |    12 | (ii) v2_short                |  0.227 |    0.167 | +15.92 [+1.61, +32.97]                    |     0.5238 |
| GW1–13 combined     |   2 | featured20 |  198 |    12 | D14 live (E4 seed 0)         |  0.227 |    0.177 | -3.60 [-13.14, +5.43]                     |     0.5043 |
| GW1–13 combined     |   2 | featured20 |  198 |    12 | D15 live (Phase 2c C seed 0) |  0.227 |    0.178 | +0.07 [-0.62, +0.73]                      |     0.508  |
| GW1–13 combined     |   3 | featured20 |  184 |    11 | (i) base rate                |  0.207 |    0.124 | +53.31 [+5.69, +96.79]                    |     0.5363 |
| GW1–13 combined     |   3 | featured20 |  184 |    11 | (ii) v2_short                |  0.207 |    0.166 | +9.66 [-3.47, +23.95]                     |     0.4927 |
| GW1–13 combined     |   3 | featured20 |  184 |    11 | D14 live (E4 seed 0)         |  0.207 |    0.177 | -3.87 [-11.37, +3.60]                     |     0.4791 |
| GW1–13 combined     |   3 | featured20 |  184 |    11 | D15 live (Phase 2c C seed 0) |  0.207 |    0.178 | +0.24 [-0.46, +0.92]                      |     0.4832 |

## Per player (live configuration, h = 1, GW1–13)

|   rank | web_name    | team        | position   |   apps |   scored |   expected |   mean_p |
|-------:|:------------|:------------|:-----------|-------:|---------:|-----------:|---------:|
|      1 | Haaland     | Man City    | FWD        |     13 |        9 |       5.63 |    0.433 |
|      2 | B.Fernandes | Man Utd     | MID        |     12 |        2 |       3.08 |    0.256 |
|      3 | Rashford    | Man Utd     | MID        |      6 |        0 |       0.73 |    0.122 |
|      4 | Barcola     | Liverpool   | MID        |     11 |        1 |       0.86 |    0.078 |
|      5 | Rogers      | Chelsea     | MID        |     13 |        5 |       2.54 |    0.195 |
|      6 | Enzo        | Man City    | MID        |     12 |        3 |       2.19 |    0.183 |
|      7 | Grealish    | Everton     | MID        |      9 |        0 |       0.55 |    0.061 |
|      8 | Saka        | Arsenal     | MID        |      7 |        3 |       1.5  |    0.214 |
|      9 | Rice        | Arsenal     | MID        |     12 |        0 |       1.21 |    0.101 |
|     10 | Gyökeres    | Arsenal     | FWD        |     10 |        0 |       1.58 |    0.158 |
|     11 | Anderson    | Man City    | MID        |     13 |        1 |       1.02 |    0.078 |
|     12 | Palmer      | Chelsea     | MID        |     13 |        3 |       3.6  |    0.277 |
|     13 | Isak        | Liverpool   | FWD        |     12 |        6 |       3.86 |    0.321 |
|     14 | Henderson   | Chelsea     | MID        |      8 |        1 |       0.31 |    0.039 |
|     15 | Garnacho    | Aston Villa | MID        |      4 |        0 |       0.27 |    0.067 |
|     16 | Welbeck     | Chelsea     | FWD        |     11 |        0 |       2.33 |    0.212 |
|     17 | Cherki      | Man City    | MID        |     10 |        4 |       1.21 |    0.121 |
|     18 | Ødegaard    | Arsenal     | MID        |     13 |        3 |       1.45 |    0.111 |
|     19 | Munoz       | Liverpool   | MID        |     12 |        3 |       1.09 |    0.091 |
|     20 | N.Jackson   | Aston Villa | FWD        |     12 |        5 |       2.94 |    0.245 |

![expected vs actual](featured20_2627_players.png)

![reliability](featured20_2627_reliability.png)
