# Phase 2c validation (2024-25) — started 2026-11-27T16:33:29Z, generated 2026-11-27T16:35:27Z

**Label: 2024-25 is also the tuning set, and the chosen config is the best of 3 new arms × 9 (W, γ). These numbers are optimistic.** Pre-registered in `reports/phase2c_config.json` at 2026-11-27T16:33:13Z.

## E4 reproduction (arm e4 = raw evidence + Q-learning)

`{"q_tables_equal": true, "preds_equal": true, "grid_equal_5dp": true, "live_config_val_ll": 0.3378653104915862, "all_equal": true}`

## Evidence diagnostics (b = 0; e does not depend on b)

|   W | env        | evidence              | c[sub, mixed, starts]   |     n |    mean |   median |   clip −1.5 |   clip +1.5 |   mean (mostly sub) |   mean (mixed) |   mean (mostly starts) |
|----:|:-----------|:----------------------|:------------------------|------:|--------:|---------:|------------:|------------:|--------------------:|---------------:|-----------------------:|
|   3 | training   | centred (mean)        | -0.459, -0.170, -0.151  | 10792 | -0.0307 |  -0.4029 |      0      |      0.1418 |             -0.0515 |        -0.0276 |                -0.0172 |
|   3 | evaluation | centred (mean)        | -0.459, -0.170, -0.151  |  7024 | -0.1152 |  -0.4618 |      0      |      0.1115 |             -0.0897 |        -0.1546 |                -0.0942 |
|   3 | training   | raw                   |                         | 10792 | -0.2448 |  -0.6654 |      0.001  |      0.1216 |             -0.4594 |        -0.1699 |                -0.1508 |
|   3 | training   | centred (fixed_point) | -0.518, -0.203, -0.170  | 10792 |  0      |  -0.3611 |      0      |      0.1443 |              0      |        -0      |                 0      |
|   3 | evaluation | raw                   |                         |  7024 | -0.3338 |  -0.7221 |      0.002  |      0.0915 |             -0.5024 |        -0.3041 |                -0.2328 |
|   3 | evaluation | centred (fixed_point) | -0.518, -0.203, -0.170  |  7024 | -0.0838 |  -0.4193 |      0      |      0.114  |             -0.0376 |        -0.1256 |                -0.0763 |
|   5 | training   | centred (mean)        | -0.422, -0.086, -0.065  | 10792 | -0.0167 |  -0.2928 |      0      |      0.1071 |             -0.0389 |        -0.011  |                -0.0048 |
|   5 | evaluation | centred (mean)        | -0.422, -0.086, -0.065  |  7024 | -0.118  |  -0.3728 |      0      |      0.0688 |             -0.0844 |        -0.1523 |                -0.1084 |
|   5 | training   | raw                   |                         | 10792 | -0.1734 |  -0.4881 |      0.0002 |      0.0915 |             -0.4222 |        -0.0863 |                -0.065  |
|   5 | training   | centred (fixed_point) | -0.466, -0.099, -0.070  | 10792 | -0      |  -0.266  |      0      |      0.1087 |              0      |        -0      |                 0      |
|   5 | evaluation | raw                   |                         |  7024 | -0.2781 |  -0.5703 |      0.0004 |      0.056  |             -0.4768 |        -0.2314 |                -0.1711 |
|   5 | evaluation | centred (fixed_point) | -0.466, -0.099, -0.070  |  7024 | -0.1008 |  -0.3508 |      0      |      0.07   |             -0.0444 |        -0.1408 |                -0.1033 |
|   8 | training   | centred (mean)        | -0.402, -0.049, +0.004  | 10792 | -0.0099 |  -0.1826 |      0      |      0.0571 |             -0.0297 |        -0.0041 |                 0      |
|   8 | evaluation | centred (mean)        | -0.402, -0.049, +0.004  |  7024 | -0.1348 |  -0.2964 |      0      |      0.0259 |             -0.0852 |        -0.1793 |                -0.1271 |
|   8 | training   | raw                   |                         | 10792 | -0.1296 |  -0.2941 |      0      |      0.0662 |             -0.4019 |        -0.0487 |                 0.0042 |
|   8 | training   | centred (fixed_point) | -0.435, -0.053, +0.004  | 10792 | -0      |  -0.1701 |      0      |      0.0574 |             -0      |         0      |                -0      |
|   8 | evaluation | raw                   |                         |  7024 | -0.2582 |  -0.4334 |      0      |      0.0236 |             -0.4734 |        -0.2263 |                -0.1229 |
|   8 | evaluation | centred (fixed_point) | -0.435, -0.053, +0.004  |  7024 | -0.1245 |  -0.2847 |      0      |      0.0268 |             -0.054  |        -0.175  |                -0.1271 |

## Fixed α grid on v2_long (Δ vs v2_long b=0 ×1000)

| evidence   |   W |   alpha |   mean_logloss |   vs_b0_x1000 |   mean_b |
|:-----------|----:|--------:|---------------:|--------------:|---------:|
| raw        |   3 |    0.05 |        0.336   |       0.93717 | -0.13593 |
| raw        |   3 |    0.1  |        0.33854 |       3.4717  | -0.20076 |
| raw        |   3 |    0.2  |        0.34362 |       8.55125 | -0.2576  |
| raw        |   3 |    0.4  |        0.35275 |      17.6808  | -0.29534 |
| raw        |   5 |    0.05 |        0.3367  |       1.63211 | -0.11138 |
| raw        |   5 |    0.1  |        0.33964 |       4.56877 | -0.16509 |
| raw        |   5 |    0.2  |        0.34514 |      10.07    | -0.21307 |
| raw        |   5 |    0.4  |        0.35346 |      18.3967  | -0.24583 |
| raw        |   8 |    0.05 |        0.33688 |       1.80874 | -0.10308 |
| raw        |   8 |    0.1  |        0.3397  |       4.63434 | -0.15284 |
| raw        |   8 |    0.2  |        0.34456 |       9.49503 | -0.19725 |
| raw        |   8 |    0.4  |        0.35093 |      15.8649  | -0.22763 |
| centred    |   3 |    0.05 |        0.33656 |       1.4903  | -0.02865 |
| centred    |   3 |    0.1  |        0.33901 |       3.94218 | -0.04471 |
| centred    |   3 |    0.2  |        0.34385 |       8.78113 | -0.06064 |
| centred    |   3 |    0.4  |        0.35261 |      17.5436  | -0.07203 |
| centred    |   5 |    0.05 |        0.33722 |       2.15736 | -0.03807 |
| centred    |   5 |    0.1  |        0.34026 |       5.19135 | -0.05775 |
| centred    |   5 |    0.2  |        0.34576 |      10.6954  | -0.07649 |
| centred    |   5 |    0.4  |        0.35397 |      18.8995  | -0.08988 |
| centred    |   8 |    0.05 |        0.33732 |       2.25439 | -0.05068 |
| centred    |   8 |    0.1  |        0.34027 |       5.20731 | -0.07533 |
| centred    |   8 |    0.2  |        0.34518 |      10.1114  | -0.09742 |
| centred    |   8 |    0.4  |        0.35145 |      16.3784  | -0.11246 |

## RL grid (mean over 5 seeds; sd = sd of the seed log losses)

| arm   |   W |   gamma |   frozen_ll |   frozen_sd |   online_ll |   online_sd |   frozen_mean_b |   online_mean_b |   frozen_mean_p_h1 |   online_mean_p_h1 |   frac_alpha0 |   frozen_vs_b0_x1000 |   online_vs_b0_x1000 |
|:------|----:|--------:|------------:|------------:|------------:|------------:|----------------:|----------------:|-------------------:|-------------------:|--------------:|---------------------:|---------------------:|
| e4    |   3 |    0.8  |     0.33787 |     0.00079 |     0.33803 |     0.00061 |        -0.19411 |        -0.18738 |            0.12258 |            0.12355 |       0.41179 |              2.79779 |              2.96365 |
| e4    |   3 |    0.9  |     0.33843 |     0.00146 |     0.33875 |     0.00087 |        -0.21767 |        -0.21629 |            0.12151 |            0.12175 |       0.39016 |              3.36004 |              3.68356 |
| e4    |   3 |    0.95 |     0.33805 |     0.00158 |     0.33843 |     0.0017  |        -0.19749 |        -0.20266 |            0.12139 |            0.12172 |       0.38001 |              2.9816  |              3.36366 |
| e4    |   5 |    0.8  |     0.33892 |     0.00098 |     0.33915 |     0.0007  |        -0.21926 |        -0.22133 |            0.11967 |            0.12023 |       0.41885 |              3.85464 |              4.07947 |
| e4    |   5 |    0.9  |     0.33837 |     0.00201 |     0.33859 |     0.00133 |        -0.25305 |        -0.23856 |            0.11641 |            0.11815 |       0.43957 |              3.30138 |              3.52258 |
| e4    |   5 |    0.95 |     0.33837 |     0.00085 |     0.33864 |     0.00108 |        -0.22494 |        -0.23905 |            0.12013 |            0.11901 |       0.37371 |              3.2982  |              3.5693  |
| e4    |   8 |    0.8  |     0.339   |     0.00144 |     0.33906 |     0.00074 |        -0.14471 |        -0.18773 |            0.12694 |            0.12315 |       0.44023 |              3.92987 |              3.98946 |
| e4    |   8 |    0.9  |     0.3386  |     0.00115 |     0.33864 |     0.00065 |        -0.15554 |        -0.18801 |            0.12505 |            0.12307 |       0.43304 |              3.53569 |              3.57177 |
| e4    |   8 |    0.95 |     0.33928 |     0.0008  |     0.33936 |     0.00041 |        -0.22719 |        -0.2288  |            0.11959 |            0.11988 |       0.39102 |              4.21527 |              4.28934 |
| A     |   3 |    0.8  |     0.33627 |     0.00082 |     0.33674 |     0.00118 |        -0.0522  |        -0.08707 |            0.13086 |            0.12885 |       0.81018 |              1.20359 |              1.67688 |
| A     |   3 |    0.9  |     0.33548 |     0.00066 |     0.3361  |     0.00099 |        -0.02628 |        -0.06828 |            0.13344 |            0.1308  |       0.83711 |              0.41047 |              1.03687 |
| A     |   3 |    0.95 |     0.33624 |     0.00077 |     0.33647 |     0.00074 |        -0.07169 |        -0.11258 |            0.13099 |            0.12792 |       0.72159 |              1.16886 |              1.39881 |
| A     |   5 |    0.8  |     0.33602 |     0.00079 |     0.33675 |     0.00072 |        -0.06015 |        -0.09771 |            0.13126 |            0.12917 |       0.82693 |              0.95746 |              1.6801  |
| A     |   5 |    0.9  |     0.33549 |     0.0003  |     0.33646 |     0.00016 |        -0.0368  |        -0.06527 |            0.13289 |            0.13153 |       0.89996 |              0.41779 |              1.38818 |
| A     |   5 |    0.95 |     0.33578 |     0.00124 |     0.33641 |     0.00112 |        -0.02494 |        -0.06067 |            0.13401 |            0.13204 |       0.88973 |              0.7111  |              1.34524 |
| A     |   8 |    0.8  |     0.33558 |     0.0006  |     0.33647 |     0.00066 |        -0.0428  |        -0.07003 |            0.13192 |            0.13094 |       0.83547 |              0.51678 |              1.40517 |
| A     |   8 |    0.9  |     0.3352  |     0.00039 |     0.33621 |     0.00051 |        -0.02429 |        -0.05904 |            0.13332 |            0.13184 |       0.90986 |              0.12977 |              1.14497 |
| A     |   8 |    0.95 |     0.33544 |     0.00034 |     0.33632 |     0.00071 |        -0.02319 |        -0.05654 |            0.13365 |            0.13213 |       0.9243  |              0.37384 |              1.25511 |
| B     |   3 |    0.8  |     0.33638 |     0.00085 |     0.33691 |     0.00052 |        -0.14207 |        -0.15388 |            0.12535 |            0.12431 |       0.36094 |              1.31272 |              1.84047 |
| B     |   3 |    0.9  |     0.33697 |     0.00055 |     0.33671 |     0.00112 |        -0.14274 |        -0.13914 |            0.12497 |            0.12605 |       0.36964 |              1.90547 |              1.64237 |
| B     |   3 |    0.95 |     0.33749 |     0.00122 |     0.33699 |     0.00112 |        -0.13909 |        -0.13925 |            0.12458 |            0.125   |       0.37401 |              2.42105 |              1.92232 |
| B     |   5 |    0.8  |     0.33812 |     0.00106 |     0.33828 |     0.00117 |        -0.13883 |        -0.14683 |            0.12633 |            0.12575 |       0.34382 |              3.05312 |              3.20999 |
| B     |   5 |    0.9  |     0.3381  |     0.00061 |     0.33838 |     0.00057 |        -0.14745 |        -0.15412 |            0.12525 |            0.12512 |       0.37014 |              3.03181 |              3.31303 |
| B     |   5 |    0.95 |     0.33771 |     0.00071 |     0.33813 |     0.00043 |        -0.1739  |        -0.17081 |            0.12172 |            0.1226  |       0.33347 |              2.63816 |              3.05776 |
| B     |   8 |    0.8  |     0.3377  |     0.0011  |     0.33797 |     0.00075 |        -0.16318 |        -0.15588 |            0.12428 |            0.12499 |       0.37293 |              2.62774 |              2.90524 |
| B     |   8 |    0.9  |     0.3382  |     0.0007  |     0.33819 |     0.00084 |        -0.1561  |        -0.17148 |            0.12442 |            0.12342 |       0.35754 |              3.13174 |              3.12217 |
| B     |   8 |    0.95 |     0.33754 |     0.00093 |     0.33825 |     0.00089 |        -0.18079 |        -0.17679 |            0.12217 |            0.12281 |       0.45231 |              2.47554 |              3.18562 |
| C     |   3 |    0.8  |     0.33591 |     0.00049 |     0.33602 |     0.00057 |        -0.06052 |        -0.08664 |            0.13132 |            0.12915 |       0.64623 |              0.84357 |              0.95422 |
| C     |   3 |    0.9  |     0.33543 |     0.00093 |     0.33592 |     0.00068 |        -0.0757  |        -0.08447 |            0.1289  |            0.1289  |       0.73484 |              0.36013 |              0.84975 |
| C     |   3 |    0.95 |     0.33558 |     0.00138 |     0.33594 |     0.0012  |        -0.05796 |        -0.07872 |            0.13082 |            0.1297  |       0.73216 |              0.51261 |              0.86749 |
| C     |   5 |    0.8  |     0.33665 |     0.00076 |     0.33718 |     0.00089 |        -0.06749 |        -0.07393 |            0.13105 |            0.13136 |       0.67542 |              1.58386 |              2.10909 |
| C     |   5 |    0.9  |     0.33584 |     0.0005  |     0.3365  |     0.00081 |        -0.05937 |        -0.07359 |            0.13163 |            0.13119 |       0.74485 |              0.77188 |              1.43644 |
| C     |   5 |    0.95 |     0.33545 |     0.00065 |     0.3363  |     0.00044 |        -0.05202 |        -0.07207 |            0.13155 |            0.13074 |       0.81567 |              0.38475 |              1.23167 |
| C     |   8 |    0.8  |     0.33616 |     0.00056 |     0.33696 |     0.00071 |        -0.02449 |        -0.04591 |            0.13406 |            0.13311 |       0.76741 |              1.09366 |              1.8962  |
| C     |   8 |    0.9  |     0.33529 |     0.00042 |     0.33624 |     0.00089 |        -0.02679 |        -0.05299 |            0.13354 |            0.13237 |       0.88624 |              0.22297 |              1.17468 |
| C     |   8 |    0.95 |     0.33509 |     4e-05   |     0.33611 |     0.0003  |        -0.00286 |        -0.03004 |            0.13511 |            0.13402 |       0.97984 |              0.02444 |              1.03776 |

## Selection and live-switch criteria (pre-registered)

`{"arm": "C", "evidence": "centred", "learner": "double_q", "W": 8, "gamma": 0.95, "mode": "frozen", "seed": 0, "why_mode": "5-seed mean val log loss at the chosen config: frozen 0.33509, online 0.33611", "best_per_arm": {"e4": {"W": 3, "gamma": 0.8}, "A": {"W": 8, "gamma": 0.9}, "B": {"W": 3, "gamma": 0.8}, "C": {"W": 8, "gamma": 0.95}}, "fixed_raw": {"alpha": 0.05, "W": 3}, "fixed_centred": {"alpha": 0.05, "W": 3}}`

| criterion    |       value |   threshold | pass   |   v2_long_b0 |          diff |
|:-------------|------------:|------------:|:-------|-------------:|--------------:|
| 1_beats_live |  0.335092   |    0.337865 | True   |   nan        | nan           |
| 2_mean_b     | -0.00285691 |    0.03     | True   |   nan        | nan           |
| 3_mean_p_h1  |  0.135111   |    0.002    | True   |     0.135347 |  -0.000235907 |

**All criteria met: True**

Fit seasons: 2022-23, 2023-24 (rows per h: {1: 11158, 2: 10982, 3: 10821}). Evaluate: **validation 2024-25 (also the tuning set: optimistic)**.
Selected on validation at 2026-11-27T16:35:22Z (pre-registered 2026-11-27T16:33:13Z): `{"arm": "C", "evidence": "centred", "learner": "double_q", "W": 8, "gamma": 0.95, "mode": "frozen", "seed": 0}`. Best (W, γ) per arm: `{"e4": {"W": 3, "gamma": 0.8}, "A": {"W": 8, "gamma": 0.9}, "B": {"W": 3, "gamma": 0.8}, "C": {"W": 8, "gamma": 0.95}}`.
Training env: 11,200 decisions in 918 player-seasons. Eval env: 7,173 decisions in 434 player-seasons.

## Model versions

- `a_base_rate` → `p2c.a_base_rate.feat-v2`
- `c_pooled_lr_v1` → `p2c.c_pooled_lr_v1.feat-v2`
- `v2_short` → `p2c.v2_short.feat-v2`
- `v2_long_b0` → `p2c.v2_long_b0.feat-v2`
- `fixed_raw_a0.05_w3` → `p2c.fixed_raw_a0.05_w3.feat-v2`
- `fixed_centred_a0.05_w3` → `p2c.fixed_centred_a0.05_w3.feat-v2`
- `e4_w3_g0.8_frozen_s0` → `p2c.e4_w3_g0.8_frozen_s0.feat-v2`
- `e4_w3_g0.8_online_s0` → `p2c.e4_w3_g0.8_online_s0.feat-v2`
- `e4_w3_g0.8_frozen_s1` → `p2c.e4_w3_g0.8_frozen_s1.feat-v2`
- `e4_w3_g0.8_online_s1` → `p2c.e4_w3_g0.8_online_s1.feat-v2`
- `e4_w3_g0.8_frozen_s2` → `p2c.e4_w3_g0.8_frozen_s2.feat-v2`
- `e4_w3_g0.8_online_s2` → `p2c.e4_w3_g0.8_online_s2.feat-v2`
- `e4_w3_g0.8_frozen_s3` → `p2c.e4_w3_g0.8_frozen_s3.feat-v2`
- `e4_w3_g0.8_online_s3` → `p2c.e4_w3_g0.8_online_s3.feat-v2`
- `e4_w3_g0.8_frozen_s4` → `p2c.e4_w3_g0.8_frozen_s4.feat-v2`
- `e4_w3_g0.8_online_s4` → `p2c.e4_w3_g0.8_online_s4.feat-v2`
- `A_w8_g0.9_frozen_s0` → `p2c.A_w8_g0.9_frozen_s0.feat-v2`
- `A_w8_g0.9_online_s0` → `p2c.A_w8_g0.9_online_s0.feat-v2`
- `A_w8_g0.9_frozen_s1` → `p2c.A_w8_g0.9_frozen_s1.feat-v2`
- `A_w8_g0.9_online_s1` → `p2c.A_w8_g0.9_online_s1.feat-v2`
- `A_w8_g0.9_frozen_s2` → `p2c.A_w8_g0.9_frozen_s2.feat-v2`
- `A_w8_g0.9_online_s2` → `p2c.A_w8_g0.9_online_s2.feat-v2`
- `A_w8_g0.9_frozen_s3` → `p2c.A_w8_g0.9_frozen_s3.feat-v2`
- `A_w8_g0.9_online_s3` → `p2c.A_w8_g0.9_online_s3.feat-v2`
- `A_w8_g0.9_frozen_s4` → `p2c.A_w8_g0.9_frozen_s4.feat-v2`
- `A_w8_g0.9_online_s4` → `p2c.A_w8_g0.9_online_s4.feat-v2`
- `B_w3_g0.8_frozen_s0` → `p2c.B_w3_g0.8_frozen_s0.feat-v2`
- `B_w3_g0.8_online_s0` → `p2c.B_w3_g0.8_online_s0.feat-v2`
- `B_w3_g0.8_frozen_s1` → `p2c.B_w3_g0.8_frozen_s1.feat-v2`
- `B_w3_g0.8_online_s1` → `p2c.B_w3_g0.8_online_s1.feat-v2`
- `B_w3_g0.8_frozen_s2` → `p2c.B_w3_g0.8_frozen_s2.feat-v2`
- `B_w3_g0.8_online_s2` → `p2c.B_w3_g0.8_online_s2.feat-v2`
- `B_w3_g0.8_frozen_s3` → `p2c.B_w3_g0.8_frozen_s3.feat-v2`
- `B_w3_g0.8_online_s3` → `p2c.B_w3_g0.8_online_s3.feat-v2`
- `B_w3_g0.8_frozen_s4` → `p2c.B_w3_g0.8_frozen_s4.feat-v2`
- `B_w3_g0.8_online_s4` → `p2c.B_w3_g0.8_online_s4.feat-v2`
- `C_w8_g0.95_frozen_s0` → `p2c.C_w8_g0.95_frozen_s0.feat-v2`
- `C_w8_g0.95_online_s0` → `p2c.C_w8_g0.95_online_s0.feat-v2`
- `C_w8_g0.95_frozen_s1` → `p2c.C_w8_g0.95_frozen_s1.feat-v2`
- `C_w8_g0.95_online_s1` → `p2c.C_w8_g0.95_online_s1.feat-v2`
- `C_w8_g0.95_frozen_s2` → `p2c.C_w8_g0.95_frozen_s2.feat-v2`
- `C_w8_g0.95_online_s2` → `p2c.C_w8_g0.95_online_s2.feat-v2`
- `C_w8_g0.95_frozen_s3` → `p2c.C_w8_g0.95_frozen_s3.feat-v2`
- `C_w8_g0.95_online_s3` → `p2c.C_w8_g0.95_online_s3.feat-v2`
- `C_w8_g0.95_frozen_s4` → `p2c.C_w8_g0.95_frozen_s4.feat-v2`
- `C_w8_g0.95_online_s4` → `p2c.C_w8_g0.95_online_s4.feat-v2`

## Comparisons

Δ = model − reference ×10⁻³; negative = the model is better. RL rows: mean over 5 seeds, range of the seed point estimates, and how many seeds' paired 95% CIs lie entirely below / above 0.

| comparison                                                       |   h | slice             |   n_rows | Δlog loss ×1000 [95% CI]                               | ΔBrier ×1000 [95% CI]      |
|:-----------------------------------------------------------------|----:|:------------------|---------:|:-------------------------------------------------------|:---------------------------|
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | all               |     7009 | mean -0.65; seeds [-0.69, -0.56]; CI<0: 0/5, CI>0: 0/5 | mean -0.269                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | newcomers         |     1227 | mean +0.16; seeds [+0.13, +0.25]; CI<0: 0/5, CI>0: 0/5 | mean +0.032                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | role_mixed_exante |     2245 | mean +3.08; seeds [+3.02, +3.30]; CI<0: 0/5, CI>0: 0/5 | mean +0.908                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | role_start_exante |     2428 | mean -7.06; seeds [-7.11, -6.91]; CI<0: 5/5, CI>0: 0/5 | mean -2.339                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | role_sub_exante   |     2336 | mean +2.42; seeds [+2.24, +2.56]; CI<0: 0/5, CI>0: 0/5 | mean +0.750                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | starters          |     4516 | mean -3.75; seeds [-3.86, -3.56]; CI<0: 5/5, CI>0: 0/5 | mean -1.264                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   1 | subs              |     2493 | mean +4.96; seeds [+4.65, +5.07]; CI<0: 0/5, CI>0: 5/5 | mean +1.533                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | all               |     6822 | mean -0.94; seeds [-0.97, -0.86]; CI<0: 0/5, CI>0: 0/5 | mean -0.247                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | newcomers         |     1203 | mean -0.12; seeds [-0.13, -0.07]; CI<0: 0/5, CI>0: 0/5 | mean -0.041                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | role_mixed_exante |     2192 | mean +2.63; seeds [+2.56, +2.85]; CI<0: 0/5, CI>0: 0/5 | mean +0.810                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | role_start_exante |     2316 | mean -6.51; seeds [-6.55, -6.36]; CI<0: 5/5, CI>0: 0/5 | mean -2.064                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | role_sub_exante   |     2314 | mean +1.25; seeds [+1.06, +1.31]; CI<0: 0/5, CI>0: 0/5 | mean +0.570                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | starters          |     4397 | mean -4.05; seeds [-4.15, -3.89]; CI<0: 5/5, CI>0: 0/5 | mean -1.216                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   2 | subs              |     2425 | mean +4.70; seeds [+4.40, +4.80]; CI<0: 0/5, CI>0: 5/5 | mean +1.510                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | all               |     6629 | mean -0.55; seeds [-0.58, -0.47]; CI<0: 0/5, CI>0: 0/5 | mean -0.079                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | newcomers         |     1177 | mean -0.11; seeds [-0.11, -0.11]; CI<0: 0/5, CI>0: 0/5 | mean -0.003                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | role_mixed_exante |     2144 | mean +0.94; seeds [+0.83, +1.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.443                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | role_start_exante |     2210 | mean -4.67; seeds [-4.88, -4.53]; CI<0: 5/5, CI>0: 0/5 | mean -1.512                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | role_sub_exante   |     2275 | mean +2.06; seeds [+1.93, +2.10]; CI<0: 0/5, CI>0: 0/5 | mean +0.821                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | starters          |     4279 | mean -3.17; seeds [-3.26, -3.04]; CI<0: 0/5, CI>0: 0/5 | mean -0.904                |
| Phase 2c chosen (C, W=8, γ=0.95, frozen) vs (ii) v2_short        |   3 | subs              |     2350 | mean +4.23; seeds [+3.93, +4.34]; CI<0: 0/5, CI>0: 5/5 | mean +1.423                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | all               |     7009 | mean +0.03; seeds [+0.00, +0.12]; CI<0: 0/5, CI>0: 0/5 | mean +0.003                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | newcomers         |     1227 | mean +0.02; seeds [-0.01, +0.11]; CI<0: 1/5, CI>0: 0/5 | mean +0.007                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | role_mixed_exante |     2245 | mean +0.06; seeds [-0.00, +0.27]; CI<0: 0/5, CI>0: 0/5 | mean +0.011                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | role_start_exante |     2428 | mean +0.05; seeds [+0.00, +0.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.002                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | role_sub_exante   |     2336 | mean -0.01; seeds [-0.18, +0.14]; CI<0: 0/5, CI>0: 0/5 | mean -0.005                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | starters          |     4516 | mean +0.11; seeds [+0.00, +0.30]; CI<0: 0/5, CI>0: 1/5 | mean +0.020                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   1 | subs              |     2493 | mean -0.11; seeds [-0.42, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.028                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | all               |     6822 | mean +0.03; seeds [-0.00, +0.10]; CI<0: 0/5, CI>0: 0/5 | mean +0.002                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | newcomers         |     1203 | mean +0.01; seeds [-0.00, +0.06]; CI<0: 0/5, CI>0: 0/5 | mean +0.007                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | role_mixed_exante |     2192 | mean +0.08; seeds [-0.00, +0.30]; CI<0: 0/5, CI>0: 0/5 | mean +0.010                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | role_start_exante |     2316 | mean +0.04; seeds [+0.00, +0.19]; CI<0: 0/5, CI>0: 0/5 | mean +0.005                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | role_sub_exante   |     2314 | mean -0.04; seeds [-0.22, +0.02]; CI<0: 0/5, CI>0: 0/5 | mean -0.008                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | starters          |     4397 | mean +0.10; seeds [-0.00, +0.26]; CI<0: 0/5, CI>0: 1/5 | mean +0.019                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   2 | subs              |     2425 | mean -0.11; seeds [-0.40, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.027                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | all               |     6629 | mean +0.02; seeds [-0.01, +0.09]; CI<0: 0/5, CI>0: 0/5 | mean -0.000                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | newcomers         |     1177 | mean -0.00; seeds [-0.01, +0.00]; CI<0: 0/5, CI>0: 0/5 | mean +0.004                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | role_mixed_exante |     2144 | mean +0.11; seeds [+0.00, +0.37]; CI<0: 0/5, CI>0: 0/5 | mean +0.015                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | role_start_exante |     2210 | mean -0.02; seeds [-0.22, +0.13]; CI<0: 0/5, CI>0: 0/5 | mean -0.008                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | role_sub_exante   |     2275 | mean -0.04; seeds [-0.17, +0.00]; CI<0: 0/5, CI>0: 0/5 | mean -0.007                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | starters          |     4279 | mean +0.08; seeds [+0.00, +0.21]; CI<0: 0/5, CI>0: 1/5 | mean +0.016                |
| Phase 2c chosen vs (iii) v2_long b=0                             |   3 | subs              |     2350 | mean -0.11; seeds [-0.41, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.030                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | all               |     7009 | mean -2.64; seeds [-2.67, -2.55]; CI<0: 5/5, CI>0: 0/5 | mean -0.554                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | newcomers         |     1227 | mean -1.39; seeds [-1.42, -1.30]; CI<0: 0/5, CI>0: 0/5 | mean -0.015                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | role_mixed_exante |     2245 | mean +0.38; seeds [+0.32, +0.60]; CI<0: 0/5, CI>0: 0/5 | mean -0.337                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | role_start_exante |     2428 | mean -5.72; seeds [-5.77, -5.57]; CI<0: 5/5, CI>0: 0/5 | mean -1.371                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | role_sub_exante   |     2336 | mean -2.34; seeds [-2.51, -2.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.088                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | starters          |     4516 | mean -5.70; seeds [-5.81, -5.50]; CI<0: 5/5, CI>0: 0/5 | mean -1.356                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   1 | subs              |     2493 | mean +2.90; seeds [+2.58, +3.01]; CI<0: 0/5, CI>0: 0/5 | mean +0.900                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | all               |     6822 | mean -3.09; seeds [-3.11, -3.01]; CI<0: 5/5, CI>0: 0/5 | mean -0.695                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | newcomers         |     1203 | mean -2.60; seeds [-2.61, -2.55]; CI<0: 0/5, CI>0: 0/5 | mean -0.264                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | role_mixed_exante |     2192 | mean -1.30; seeds [-1.38, -1.08]; CI<0: 0/5, CI>0: 0/5 | mean -0.717                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | role_start_exante |     2316 | mean -4.76; seeds [-4.80, -4.61]; CI<0: 5/5, CI>0: 0/5 | mean -1.176                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | role_sub_exante   |     2314 | mean -3.11; seeds [-3.29, -3.04]; CI<0: 1/5, CI>0: 0/5 | mean -0.191                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | starters          |     4397 | mean -5.93; seeds [-6.03, -5.77]; CI<0: 5/5, CI>0: 0/5 | mean -1.462                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   2 | subs              |     2425 | mean +2.07; seeds [+1.77, +2.17]; CI<0: 0/5, CI>0: 0/5 | mean +0.697                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | all               |     6629 | mean -2.69; seeds [-2.71, -2.61]; CI<0: 5/5, CI>0: 0/5 | mean -0.529                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | newcomers         |     1177 | mean -2.66; seeds [-2.67, -2.66]; CI<0: 0/5, CI>0: 0/5 | mean -0.416                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | role_mixed_exante |     2144 | mean -1.29; seeds [-1.40, -1.03]; CI<0: 0/5, CI>0: 0/5 | mean -0.603                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | role_start_exante |     2210 | mean -3.82; seeds [-4.02, -3.67]; CI<0: 5/5, CI>0: 0/5 | mean -0.884                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | role_sub_exante   |     2275 | mean -2.91; seeds [-3.04, -2.87]; CI<0: 0/5, CI>0: 0/5 | mean -0.115                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | starters          |     4279 | mean -5.29; seeds [-5.37, -5.16]; CI<0: 5/5, CI>0: 0/5 | mean -1.226                |
| Phase 2c chosen vs current live (E4 frozen W3 γ0.8, seed 0)      |   3 | subs              |     2350 | mean +2.05; seeds [+1.75, +2.16]; CI<0: 0/5, CI>0: 0/5 | mean +0.740                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | all               |     7009 | mean -1.58; seeds [-1.61, -1.49]; CI<0: 4/5, CI>0: 0/5 | mean -0.722                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | newcomers         |     1227 | mean -1.97; seeds [-2.00, -1.88]; CI<0: 0/5, CI>0: 0/5 | mean -0.830                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | role_mixed_exante |     2245 | mean -1.61; seeds [-1.67, -1.39]; CI<0: 0/5, CI>0: 0/5 | mean -0.730                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | role_start_exante |     2428 | mean -4.36; seeds [-4.41, -4.21]; CI<0: 5/5, CI>0: 0/5 | mean -1.695                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | role_sub_exante   |     2336 | mean +1.34; seeds [+1.17, +1.49]; CI<0: 0/5, CI>0: 0/5 | mean +0.297                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | starters          |     4516 | mean -2.18; seeds [-2.29, -1.99]; CI<0: 5/5, CI>0: 0/5 | mean -0.950                |
| Phase 2c chosen vs best fixed α (centred)                        |   1 | subs              |     2493 | mean -0.48; seeds [-0.80, -0.37]; CI<0: 0/5, CI>0: 0/5 | mean -0.309                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | all               |     6822 | mean -1.49; seeds [-1.51, -1.41]; CI<0: 4/5, CI>0: 0/5 | mean -0.665                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | newcomers         |     1203 | mean -1.88; seeds [-1.90, -1.83]; CI<0: 0/5, CI>0: 0/5 | mean -0.744                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | role_mixed_exante |     2192 | mean -1.52; seeds [-1.59, -1.30]; CI<0: 0/5, CI>0: 0/5 | mean -0.588                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | role_start_exante |     2316 | mean -3.39; seeds [-3.43, -3.24]; CI<0: 5/5, CI>0: 0/5 | mean -1.444                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | role_sub_exante   |     2314 | mean +0.45; seeds [+0.27, +0.51]; CI<0: 0/5, CI>0: 0/5 | mean +0.041                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | starters          |     4397 | mean -1.78; seeds [-1.88, -1.62]; CI<0: 3/5, CI>0: 0/5 | mean -0.756                |
| Phase 2c chosen vs best fixed α (centred)                        |   2 | subs              |     2425 | mean -0.95; seeds [-1.25, -0.84]; CI<0: 0/5, CI>0: 0/5 | mean -0.502                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | all               |     6629 | mean -1.34; seeds [-1.36, -1.26]; CI<0: 0/5, CI>0: 0/5 | mean -0.613                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | newcomers         |     1177 | mean -1.62; seeds [-1.62, -1.62]; CI<0: 0/5, CI>0: 0/5 | mean -0.685                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | role_mixed_exante |     2144 | mean -1.73; seeds [-1.83, -1.46]; CI<0: 0/5, CI>0: 0/5 | mean -0.692                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | role_start_exante |     2210 | mean -2.77; seeds [-2.98, -2.63]; CI<0: 4/5, CI>0: 0/5 | mean -1.177                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | role_sub_exante   |     2275 | mean +0.43; seeds [+0.30, +0.47]; CI<0: 0/5, CI>0: 0/5 | mean +0.010                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | starters          |     4279 | mean -1.46; seeds [-1.55, -1.33]; CI<0: 0/5, CI>0: 0/5 | mean -0.625                |
| Phase 2c chosen vs best fixed α (centred)                        |   3 | subs              |     2350 | mean -1.11; seeds [-1.41, -1.00]; CI<0: 0/5, CI>0: 0/5 | mean -0.592                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | all               |     7009 | mean +2.95; seeds [+1.94, +3.96]; CI<0: 0/5, CI>0: 4/5 | mean +0.727                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | newcomers         |     1227 | mean +2.83; seeds [+1.41, +4.23]; CI<0: 0/5, CI>0: 0/5 | mean +0.653                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | role_mixed_exante |     2245 | mean +1.22; seeds [-0.51, +3.45]; CI<0: 0/5, CI>0: 0/5 | mean +0.487                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | role_start_exante |     2428 | mean +5.71; seeds [+3.66, +8.05]; CI<0: 0/5, CI>0: 5/5 | mean +1.540                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | role_sub_exante   |     2336 | mean +1.73; seeds [-0.34, +3.72]; CI<0: 0/5, CI>0: 0/5 | mean +0.113                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | starters          |     4516 | mean +6.75; seeds [+4.86, +8.04]; CI<0: 0/5, CI>0: 5/5 | mean +1.787                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   1 | subs              |     2493 | mean -3.95; seeds [-7.39, -1.32]; CI<0: 3/5, CI>0: 0/5 | mean -1.193                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | all               |     6822 | mean +2.82; seeds [+1.54, +3.75]; CI<0: 0/5, CI>0: 4/5 | mean +0.680                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | newcomers         |     1203 | mean +3.18; seeds [+2.49, +4.65]; CI<0: 0/5, CI>0: 1/5 | mean +0.749                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | role_mixed_exante |     2192 | mean +2.25; seeds [+1.29, +3.57]; CI<0: 0/5, CI>0: 0/5 | mean +0.505                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | role_start_exante |     2316 | mean +4.23; seeds [+2.42, +6.31]; CI<0: 0/5, CI>0: 4/5 | mean +1.310                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | role_sub_exante   |     2314 | mean +1.94; seeds [-0.77, +4.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.214                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | starters          |     4397 | mean +6.12; seeds [+3.95, +7.58]; CI<0: 0/5, CI>0: 5/5 | mean +1.576                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   2 | subs              |     2425 | mean -3.17; seeds [-7.60, -0.39]; CI<0: 1/5, CI>0: 0/5 | mean -0.945                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | all               |     6629 | mean +2.63; seeds [+1.38, +3.73]; CI<0: 0/5, CI>0: 3/5 | mean +0.592                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | newcomers         |     1177 | mean +2.70; seeds [+1.96, +3.73]; CI<0: 0/5, CI>0: 0/5 | mean +0.678                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | role_mixed_exante |     2144 | mean +2.68; seeds [+1.21, +4.89]; CI<0: 0/5, CI>0: 0/5 | mean +0.639                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | role_start_exante |     2210 | mean +3.83; seeds [+2.61, +6.12]; CI<0: 0/5, CI>0: 4/5 | mean +1.115                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | role_sub_exante   |     2275 | mean +1.42; seeds [-0.26, +2.96]; CI<0: 0/5, CI>0: 0/5 | mean +0.040                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | starters          |     4279 | mean +5.81; seeds [+4.01, +7.51]; CI<0: 0/5, CI>0: 5/5 | mean +1.440                |
| arm e4 (raw, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0            |   3 | subs              |     2350 | mean -3.15; seeds [-7.88, -0.16]; CI<0: 1/5, CI>0: 0/5 | mean -0.952                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | all               |     7009 | mean +2.91; seeds [+2.10, +3.64]; CI<0: 0/5, CI>0: 4/5 | mean +0.776                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | newcomers         |     1227 | mean +2.10; seeds [+0.62, +3.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.510                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | role_mixed_exante |     2245 | mean +1.05; seeds [-0.90, +2.59]; CI<0: 0/5, CI>0: 0/5 | mean +0.469                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | role_start_exante |     2428 | mean +6.19; seeds [+4.70, +7.96]; CI<0: 0/5, CI>0: 5/5 | mean +1.750                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | role_sub_exante   |     2336 | mean +1.28; seeds [-0.12, +2.27]; CI<0: 0/5, CI>0: 0/5 | mean +0.059                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | starters          |     4516 | mean +6.66; seeds [+4.20, +7.90]; CI<0: 0/5, CI>0: 5/5 | mean +1.868                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   1 | subs              |     2493 | mean -3.89; seeds [-6.08, -1.71]; CI<0: 4/5, CI>0: 0/5 | mean -1.202                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | all               |     6822 | mean +3.03; seeds [+2.13, +3.93]; CI<0: 0/5, CI>0: 4/5 | mean +0.773                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | newcomers         |     1203 | mean +2.48; seeds [+0.83, +3.70]; CI<0: 0/5, CI>0: 0/5 | mean +0.592                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | role_mixed_exante |     2192 | mean +2.02; seeds [-0.05, +5.16]; CI<0: 0/5, CI>0: 1/5 | mean +0.486                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | role_start_exante |     2316 | mean +5.42; seeds [+3.50, +6.83]; CI<0: 0/5, CI>0: 5/5 | mean +1.647                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | role_sub_exante   |     2314 | mean +1.60; seeds [+0.26, +2.83]; CI<0: 0/5, CI>0: 0/5 | mean +0.170                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | starters          |     4397 | mean +6.44; seeds [+3.76, +7.81]; CI<0: 0/5, CI>0: 5/5 | mean +1.725                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   2 | subs              |     2425 | mean -3.14; seeds [-5.54, -0.82]; CI<0: 2/5, CI>0: 0/5 | mean -0.954                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | all               |     6629 | mean +2.95; seeds [+1.97, +3.60]; CI<0: 0/5, CI>0: 3/5 | mean +0.705                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | newcomers         |     1177 | mean +2.05; seeds [+0.50, +3.75]; CI<0: 0/5, CI>0: 1/5 | mean +0.545                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | role_mixed_exante |     2144 | mean +2.08; seeds [+0.02, +5.22]; CI<0: 0/5, CI>0: 0/5 | mean +0.486                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | role_start_exante |     2210 | mean +5.54; seeds [+3.16, +7.13]; CI<0: 0/5, CI>0: 5/5 | mean +1.606                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | role_sub_exante   |     2275 | mean +1.26; seeds [-0.10, +2.66]; CI<0: 0/5, CI>0: 0/5 | mean +0.037                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | starters          |     4279 | mean +6.33; seeds [+3.40, +8.37]; CI<0: 0/5, CI>0: 5/5 | mean +1.633                |
| arm e4 (raw, q) W=3 γ=0.8 online vs (iii) v2_long b=0            |   3 | subs              |     2350 | mean -3.20; seeds [-5.08, -0.63]; CI<0: 2/5, CI>0: 0/5 | mean -0.984                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | all               |     7009 | mean +0.19; seeds [-0.23, +0.87]; CI<0: 0/5, CI>0: 0/5 | mean +0.036                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | newcomers         |     1227 | mean +0.12; seeds [-0.01, +0.49]; CI<0: 1/5, CI>0: 0/5 | mean +0.029                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | role_mixed_exante |     2245 | mean +0.20; seeds [-0.68, +0.88]; CI<0: 0/5, CI>0: 1/5 | mean +0.005                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | role_start_exante |     2428 | mean +0.57; seeds [+0.00, +1.55]; CI<0: 0/5, CI>0: 0/5 | mean +0.155                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | role_sub_exante   |     2336 | mean -0.22; seeds [-1.24, +0.30]; CI<0: 1/5, CI>0: 0/5 | mean -0.058                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | starters          |     4516 | mean +0.61; seeds [+0.00, +1.81]; CI<0: 0/5, CI>0: 1/5 | mean +0.160                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   1 | subs              |     2493 | mean -0.57; seeds [-1.95, +0.83]; CI<0: 2/5, CI>0: 0/5 | mean -0.190                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | all               |     6822 | mean +0.12; seeds [-0.29, +0.68]; CI<0: 0/5, CI>0: 0/5 | mean +0.028                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | newcomers         |     1203 | mean +0.04; seeds [-0.01, +0.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.022                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | role_mixed_exante |     2192 | mean +0.18; seeds [-0.69, +0.94]; CI<0: 0/5, CI>0: 0/5 | mean -0.016                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | role_start_exante |     2316 | mean +0.50; seeds [-0.08, +1.37]; CI<0: 0/5, CI>0: 0/5 | mean +0.174                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | role_sub_exante   |     2314 | mean -0.31; seeds [-1.22, +0.37]; CI<0: 1/5, CI>0: 0/5 | mean -0.078                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | starters          |     4397 | mean +0.55; seeds [-0.00, +1.61]; CI<0: 0/5, CI>0: 1/5 | mean +0.157                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   2 | subs              |     2425 | mean -0.66; seeds [-2.13, +0.71]; CI<0: 3/5, CI>0: 0/5 | mean -0.207                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | all               |     6629 | mean +0.08; seeds [-0.30, +0.54]; CI<0: 0/5, CI>0: 0/5 | mean +0.015                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | newcomers         |     1177 | mean +0.05; seeds [-0.00, +0.22]; CI<0: 0/5, CI>0: 0/5 | mean +0.021                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | role_mixed_exante |     2144 | mean +0.04; seeds [-0.83, +0.97]; CI<0: 0/5, CI>0: 0/5 | mean -0.035                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | role_start_exante |     2210 | mean +0.36; seeds [-0.20, +1.06]; CI<0: 0/5, CI>0: 0/5 | mean +0.136                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | role_sub_exante   |     2275 | mean -0.16; seeds [-1.11, +0.64]; CI<0: 0/5, CI>0: 0/5 | mean -0.056                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | starters          |     4279 | mean +0.50; seeds [+0.00, +1.42]; CI<0: 0/5, CI>0: 1/5 | mean +0.145                |
| arm A (raw, double_q) W=8 γ=0.9 frozen vs (iii) v2_long b=0      |   3 | subs              |     2350 | mean -0.70; seeds [-2.09, +0.45]; CI<0: 3/5, CI>0: 0/5 | mean -0.223                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | all               |     7009 | mean +1.32; seeds [+0.79, +1.82]; CI<0: 0/5, CI>0: 3/5 | mean +0.417                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | newcomers         |     1227 | mean +1.04; seeds [+0.73, +1.44]; CI<0: 0/5, CI>0: 0/5 | mean +0.280                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | role_mixed_exante |     2245 | mean +1.06; seeds [+0.30, +2.11]; CI<0: 0/5, CI>0: 0/5 | mean +0.345                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | role_start_exante |     2428 | mean +2.76; seeds [+1.73, +4.33]; CI<0: 0/5, CI>0: 4/5 | mean +0.930                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | role_sub_exante   |     2336 | mean +0.06; seeds [-0.70, +1.26]; CI<0: 0/5, CI>0: 0/5 | mean -0.048                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | starters          |     4516 | mean +2.49; seeds [+1.54, +3.20]; CI<0: 0/5, CI>0: 4/5 | mean +0.776                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   1 | subs              |     2493 | mean -0.81; seeds [-2.70, -0.17]; CI<0: 1/5, CI>0: 0/5 | mean -0.235                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | all               |     6822 | mean +1.12; seeds [+0.51, +1.71]; CI<0: 0/5, CI>0: 2/5 | mean +0.389                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | newcomers         |     1203 | mean +0.89; seeds [+0.68, +1.15]; CI<0: 0/5, CI>0: 0/5 | mean +0.268                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | role_mixed_exante |     2192 | mean +1.22; seeds [+0.41, +2.12]; CI<0: 0/5, CI>0: 0/5 | mean +0.263                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | role_start_exante |     2316 | mean +2.29; seeds [+1.40, +4.57]; CI<0: 0/5, CI>0: 3/5 | mean +0.961                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | role_sub_exante   |     2314 | mean -0.13; seeds [-0.85, +1.25]; CI<0: 0/5, CI>0: 0/5 | mean -0.065                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | starters          |     4397 | mean +2.23; seeds [+1.42, +3.09]; CI<0: 0/5, CI>0: 4/5 | mean +0.721                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   2 | subs              |     2425 | mean -0.88; seeds [-2.47, -0.13]; CI<0: 1/5, CI>0: 0/5 | mean -0.213                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | all               |     6629 | mean +1.00; seeds [+0.32, +1.64]; CI<0: 0/5, CI>0: 2/5 | mean +0.372                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | newcomers         |     1177 | mean +0.60; seeds [+0.26, +0.99]; CI<0: 0/5, CI>0: 0/5 | mean +0.226                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | role_mixed_exante |     2144 | mean +0.99; seeds [+0.31, +1.97]; CI<0: 0/5, CI>0: 0/5 | mean +0.257                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | role_start_exante |     2210 | mean +2.15; seeds [+1.35, +3.73]; CI<0: 0/5, CI>0: 2/5 | mean +0.920                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | role_sub_exante   |     2275 | mean -0.12; seeds [-1.00, +1.20]; CI<0: 0/5, CI>0: 0/5 | mean -0.053                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | starters          |     4279 | mean +2.09; seeds [+1.28, +2.85]; CI<0: 0/5, CI>0: 4/5 | mean +0.697                |
| arm A (raw, double_q) W=8 γ=0.9 online vs (iii) v2_long b=0      |   3 | subs              |     2350 | mean -0.99; seeds [-2.53, -0.22]; CI<0: 1/5, CI>0: 0/5 | mean -0.220                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | all               |     7009 | mean +1.11; seeds [+0.00, +2.51]; CI<0: 0/5, CI>0: 1/5 | mean +0.372                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | newcomers         |     1227 | mean +2.09; seeds [+1.13, +3.77]; CI<0: 0/5, CI>0: 0/5 | mean +0.792                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | role_mixed_exante |     2245 | mean -0.10; seeds [-1.59, +2.53]; CI<0: 0/5, CI>0: 0/5 | mean +0.062                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | role_start_exante |     2428 | mean +3.79; seeds [+2.66, +4.64]; CI<0: 0/5, CI>0: 4/5 | mean +1.095                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | role_sub_exante   |     2336 | mean -0.51; seeds [-1.62, +0.81]; CI<0: 1/5, CI>0: 0/5 | mean -0.082                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | starters          |     4516 | mean +3.68; seeds [+2.05, +4.73]; CI<0: 0/5, CI>0: 5/5 | mean +1.119                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   1 | subs              |     2493 | mean -3.55; seeds [-5.04, -1.03]; CI<0: 4/5, CI>0: 0/5 | mean -0.981                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | all               |     6822 | mean +1.38; seeds [+0.44, +2.74]; CI<0: 0/5, CI>0: 1/5 | mean +0.421                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | newcomers         |     1203 | mean +2.45; seeds [+1.42, +4.28]; CI<0: 0/5, CI>0: 0/5 | mean +0.842                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | role_mixed_exante |     2192 | mean +0.66; seeds [-0.90, +3.22]; CI<0: 0/5, CI>0: 0/5 | mean +0.094                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | role_start_exante |     2316 | mean +3.34; seeds [+3.11, +3.61]; CI<0: 0/5, CI>0: 4/5 | mean +1.097                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | role_sub_exante   |     2314 | mean +0.08; seeds [-1.02, +1.69]; CI<0: 0/5, CI>0: 0/5 | mean +0.053                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | starters          |     4397 | mean +3.80; seeds [+2.41, +4.77]; CI<0: 0/5, CI>0: 5/5 | mean +1.098                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   2 | subs              |     2425 | mean -3.03; seeds [-4.85, -0.51]; CI<0: 4/5, CI>0: 0/5 | mean -0.807                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | all               |     6629 | mean +1.45; seeds [+0.51, +2.71]; CI<0: 0/5, CI>0: 1/5 | mean +0.408                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | newcomers         |     1177 | mean +2.17; seeds [+1.21, +3.24]; CI<0: 0/5, CI>0: 0/5 | mean +0.768                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | role_mixed_exante |     2144 | mean +1.38; seeds [-0.67, +4.24]; CI<0: 0/5, CI>0: 0/5 | mean +0.296                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | role_start_exante |     2210 | mean +2.88; seeds [+1.78, +3.69]; CI<0: 0/5, CI>0: 2/5 | mean +0.883                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | role_sub_exante   |     2275 | mean +0.13; seeds [-0.92, +2.17]; CI<0: 0/5, CI>0: 1/5 | mean +0.051                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | starters          |     4279 | mean +3.85; seeds [+2.53, +4.64]; CI<0: 0/5, CI>0: 5/5 | mean +1.075                |
| arm B (centred, q) W=3 γ=0.8 frozen vs (iii) v2_long b=0         |   3 | subs              |     2350 | mean -2.91; seeds [-4.66, -0.27]; CI<0: 3/5, CI>0: 0/5 | mean -0.807                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | all               |     7009 | mean +1.69; seeds [+0.86, +2.29]; CI<0: 0/5, CI>0: 1/5 | mean +0.556                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | newcomers         |     1227 | mean +2.96; seeds [+0.57, +4.94]; CI<0: 0/5, CI>0: 2/5 | mean +0.919                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | role_mixed_exante |     2245 | mean +0.91; seeds [-0.14, +1.84]; CI<0: 0/5, CI>0: 0/5 | mean +0.324                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | role_start_exante |     2428 | mean +4.86; seeds [+3.12, +6.82]; CI<0: 0/5, CI>0: 5/5 | mean +1.462                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | role_sub_exante   |     2336 | mean -0.87; seeds [-1.67, -0.35]; CI<0: 0/5, CI>0: 0/5 | mean -0.163                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | starters          |     4516 | mean +5.01; seeds [+3.33, +6.77]; CI<0: 0/5, CI>0: 5/5 | mean +1.520                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   1 | subs              |     2493 | mean -4.33; seeds [-5.82, -3.29]; CI<0: 5/5, CI>0: 0/5 | mean -1.191                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | all               |     6822 | mean +1.88; seeds [+1.04, +2.46]; CI<0: 0/5, CI>0: 2/5 | mean +0.574                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | newcomers         |     1203 | mean +2.95; seeds [+0.17, +4.93]; CI<0: 0/5, CI>0: 2/5 | mean +0.897                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | role_mixed_exante |     2192 | mean +1.49; seeds [+0.22, +2.64]; CI<0: 0/5, CI>0: 0/5 | mean +0.335                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | role_start_exante |     2316 | mean +4.43; seeds [+2.93, +6.06]; CI<0: 0/5, CI>0: 5/5 | mean +1.411                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | role_sub_exante   |     2314 | mean -0.31; seeds [-1.18, +0.21]; CI<0: 0/5, CI>0: 0/5 | mean -0.037                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | starters          |     4397 | mean +4.96; seeds [+3.12, +6.57]; CI<0: 0/5, CI>0: 5/5 | mean +1.439                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   2 | subs              |     2425 | mean -3.70; seeds [-5.06, -2.42]; CI<0: 4/5, CI>0: 0/5 | mean -0.995                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | all               |     6629 | mean +1.95; seeds [+1.50, +2.55]; CI<0: 0/5, CI>0: 1/5 | mean +0.541                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | newcomers         |     1177 | mean +2.78; seeds [-0.42, +5.41]; CI<0: 0/5, CI>0: 2/5 | mean +0.850                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | role_mixed_exante |     2144 | mean +1.93; seeds [+0.59, +3.03]; CI<0: 0/5, CI>0: 0/5 | mean +0.463                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | role_start_exante |     2210 | mean +4.13; seeds [+2.97, +5.30]; CI<0: 0/5, CI>0: 5/5 | mean +1.222                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | role_sub_exante   |     2275 | mean -0.14; seeds [-0.94, +0.63]; CI<0: 0/5, CI>0: 0/5 | mean -0.048                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | starters          |     4279 | mean +4.89; seeds [+3.52, +6.53]; CI<0: 0/5, CI>0: 5/5 | mean +1.353                |
| arm B (centred, q) W=3 γ=0.8 online vs (iii) v2_long b=0         |   3 | subs              |     2350 | mean -3.39; seeds [-4.71, -1.94]; CI<0: 3/5, CI>0: 0/5 | mean -0.939                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | all               |     7009 | mean +0.03; seeds [+0.00, +0.12]; CI<0: 0/5, CI>0: 0/5 | mean +0.003                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | newcomers         |     1227 | mean +0.02; seeds [-0.01, +0.11]; CI<0: 1/5, CI>0: 0/5 | mean +0.007                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | role_mixed_exante |     2245 | mean +0.06; seeds [-0.00, +0.27]; CI<0: 0/5, CI>0: 0/5 | mean +0.011                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | role_start_exante |     2428 | mean +0.05; seeds [+0.00, +0.20]; CI<0: 0/5, CI>0: 0/5 | mean +0.002                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | role_sub_exante   |     2336 | mean -0.01; seeds [-0.18, +0.14]; CI<0: 0/5, CI>0: 0/5 | mean -0.005                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | starters          |     4516 | mean +0.11; seeds [+0.00, +0.30]; CI<0: 0/5, CI>0: 1/5 | mean +0.020                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   1 | subs              |     2493 | mean -0.11; seeds [-0.42, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.028                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | all               |     6822 | mean +0.03; seeds [-0.00, +0.10]; CI<0: 0/5, CI>0: 0/5 | mean +0.002                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | newcomers         |     1203 | mean +0.01; seeds [-0.00, +0.06]; CI<0: 0/5, CI>0: 0/5 | mean +0.007                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | role_mixed_exante |     2192 | mean +0.08; seeds [-0.00, +0.30]; CI<0: 0/5, CI>0: 0/5 | mean +0.010                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | role_start_exante |     2316 | mean +0.04; seeds [+0.00, +0.19]; CI<0: 0/5, CI>0: 0/5 | mean +0.005                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | role_sub_exante   |     2314 | mean -0.04; seeds [-0.22, +0.02]; CI<0: 0/5, CI>0: 0/5 | mean -0.008                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | starters          |     4397 | mean +0.10; seeds [-0.00, +0.26]; CI<0: 0/5, CI>0: 1/5 | mean +0.019                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   2 | subs              |     2425 | mean -0.11; seeds [-0.40, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.027                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | all               |     6629 | mean +0.02; seeds [-0.01, +0.09]; CI<0: 0/5, CI>0: 0/5 | mean -0.000                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | newcomers         |     1177 | mean -0.00; seeds [-0.01, +0.00]; CI<0: 0/5, CI>0: 0/5 | mean +0.004                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | role_mixed_exante |     2144 | mean +0.11; seeds [+0.00, +0.37]; CI<0: 0/5, CI>0: 0/5 | mean +0.015                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | role_start_exante |     2210 | mean -0.02; seeds [-0.22, +0.13]; CI<0: 0/5, CI>0: 0/5 | mean -0.008                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | role_sub_exante   |     2275 | mean -0.04; seeds [-0.17, +0.00]; CI<0: 0/5, CI>0: 0/5 | mean -0.007                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | starters          |     4279 | mean +0.08; seeds [+0.00, +0.21]; CI<0: 0/5, CI>0: 1/5 | mean +0.016                |
| arm C (centred, double_q) W=8 γ=0.95 frozen vs (iii) v2_long b=0 |   3 | subs              |     2350 | mean -0.11; seeds [-0.41, +0.00]; CI<0: 1/5, CI>0: 0/5 | mean -0.030                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | all               |     7009 | mean +1.20; seeds [+0.86, +1.62]; CI<0: 0/5, CI>0: 3/5 | mean +0.425                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | newcomers         |     1227 | mean +1.28; seeds [+0.26, +2.45]; CI<0: 0/5, CI>0: 1/5 | mean +0.478                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | role_mixed_exante |     2245 | mean +1.54; seeds [-0.02, +3.23]; CI<0: 0/5, CI>0: 3/5 | mean +0.514                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | role_start_exante |     2428 | mean +1.83; seeds [+1.23, +2.29]; CI<0: 0/5, CI>0: 3/5 | mean +0.679                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | role_sub_exante   |     2336 | mean +0.20; seeds [-0.04, +0.54]; CI<0: 0/5, CI>0: 0/5 | mean +0.076                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | starters          |     4516 | mean +1.85; seeds [+1.18, +2.30]; CI<0: 0/5, CI>0: 4/5 | mean +0.642                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   1 | subs              |     2493 | mean +0.01; seeds [-1.75, +0.68]; CI<0: 1/5, CI>0: 0/5 | mean +0.032                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | all               |     6822 | mean +1.01; seeds [+0.62, +1.29]; CI<0: 0/5, CI>0: 3/5 | mean +0.372                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | newcomers         |     1203 | mean +0.98; seeds [-0.21, +2.12]; CI<0: 0/5, CI>0: 0/5 | mean +0.392                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | role_mixed_exante |     2192 | mean +1.40; seeds [+0.69, +3.08]; CI<0: 0/5, CI>0: 1/5 | mean +0.379                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | role_start_exante |     2316 | mean +1.44; seeds [+0.90, +2.25]; CI<0: 0/5, CI>0: 1/5 | mean +0.650                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | role_sub_exante   |     2314 | mean +0.22; seeds [-0.10, +0.65]; CI<0: 0/5, CI>0: 0/5 | mean +0.088                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | starters          |     4397 | mean +1.60; seeds [+0.88, +2.30]; CI<0: 0/5, CI>0: 3/5 | mean +0.555                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   2 | subs              |     2425 | mean -0.06; seeds [-1.85, +0.95]; CI<0: 1/5, CI>0: 0/5 | mean +0.041                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | all               |     6629 | mean +0.90; seeds [+0.54, +1.14]; CI<0: 0/5, CI>0: 3/5 | mean +0.361                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | newcomers         |     1177 | mean +0.90; seeds [-0.23, +1.78]; CI<0: 0/5, CI>0: 0/5 | mean +0.384                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | role_mixed_exante |     2144 | mean +1.26; seeds [-0.09, +2.86]; CI<0: 0/5, CI>0: 1/5 | mean +0.384                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | role_start_exante |     2210 | mean +1.45; seeds [+0.83, +2.03]; CI<0: 0/5, CI>0: 2/5 | mean +0.633                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | role_sub_exante   |     2275 | mean +0.04; seeds [-0.33, +0.33]; CI<0: 0/5, CI>0: 0/5 | mean +0.076                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | starters          |     4279 | mean +1.47; seeds [+0.93, +2.00]; CI<0: 0/5, CI>0: 3/5 | mean +0.530                |
| arm C (centred, double_q) W=8 γ=0.95 online vs (iii) v2_long b=0 |   3 | subs              |     2350 | mean -0.13; seeds [-2.13, +1.11]; CI<0: 1/5, CI>0: 0/5 | mean +0.055                |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | all               |     7009 | +1.61 [+0.06, +3.07]                                   | +0.725 [+0.222, +1.230]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | newcomers         |     1227 | +2.00 [-1.02, +4.93]                                   | +0.837 [+0.026, +1.695]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | role_mixed_exante |     2245 | +1.67 [-0.77, +4.14]                                   | +0.741 [+0.063, +1.442]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | role_start_exante |     2428 | +4.41 [+1.45, +7.26]                                   | +1.697 [+0.617, +2.772]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | role_sub_exante   |     2336 | -1.35 [-3.17, +0.30]                                   | -0.302 [-0.754, +0.096]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | starters          |     4516 | +2.29 [+0.51, +4.09]                                   | +0.970 [+0.322, +1.618]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   1 | subs              |     2493 | +0.37 [-1.51, +2.13]                                   | +0.281 [-0.206, +0.760]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | all               |     6822 | +1.51 [+0.06, +2.98]                                   | +0.668 [+0.166, +1.162]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | newcomers         |     1203 | +1.89 [-0.91, +4.76]                                   | +0.751 [-0.035, +1.571]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | role_mixed_exante |     2192 | +1.59 [-1.09, +4.58]                                   | +0.598 [-0.207, +1.417]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | role_start_exante |     2316 | +3.43 [+0.72, +5.98]                                   | +1.449 [+0.378, +2.433]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | role_sub_exante   |     2314 | -0.49 [-2.12, +1.08]                                   | -0.049 [-0.460, +0.328]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | starters          |     4397 | +1.88 [+0.07, +3.65]                                   | +0.774 [+0.119, +1.451]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   2 | subs              |     2425 | +0.84 [-1.10, +2.82]                                   | +0.474 [-0.036, +1.018]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | all               |     6629 | +1.35 [-0.06, +2.84]                                   | +0.613 [+0.124, +1.112]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | newcomers         |     1177 | +1.62 [-1.28, +4.37]                                   | +0.689 [-0.107, +1.522]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | role_mixed_exante |     2144 | +1.83 [-0.85, +4.86]                                   | +0.708 [-0.035, +1.504]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | role_start_exante |     2210 | +2.75 [+0.05, +5.51]                                   | +1.169 [+0.099, +2.269]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | role_sub_exante   |     2275 | -0.47 [-1.88, +0.96]                                   | -0.018 [-0.364, +0.350]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | starters          |     4279 | +1.55 [-0.19, +3.33]                                   | +0.641 [+0.001, +1.307]    |
| best fixed α (centred) vs (iii) v2_long b=0                      |   3 | subs              |     2350 | +1.00 [-0.82, +2.75]                                   | +0.562 [+0.048, +1.085]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | all               |     7009 | +1.21 [-0.49, +2.92]                                   | +0.383 [-0.080, +0.889]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | newcomers         |     1227 | +1.71 [-1.38, +4.69]                                   | +0.616 [+0.027, +1.230]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | role_mixed_exante |     2245 | -0.33 [-2.97, +2.49]                                   | -0.010 [-0.721, +0.741]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | role_start_exante |     2428 | +4.42 [+1.25, +7.66]                                   | +1.414 [+0.392, +2.472]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | role_sub_exante   |     2336 | -0.65 [-2.77, +1.43]                                   | -0.309 [-0.693, +0.071]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | starters          |     4516 | +3.96 [+1.87, +6.01]                                   | +1.149 [+0.524, +1.782]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   1 | subs              |     2493 | -3.78 [-6.09, -1.64]                                   | -1.003 [-1.477, -0.530]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | all               |     6822 | +0.94 [-0.75, +2.61]                                   | +0.294 [-0.154, +0.748]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | newcomers         |     1203 | +1.50 [-1.49, +4.52]                                   | +0.541 [-0.021, +1.112]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | role_mixed_exante |     2192 | -0.05 [-3.25, +3.43]                                   | -0.085 [-0.861, +0.755]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | role_start_exante |     2316 | +3.27 [+0.61, +5.81]                                   | +1.168 [+0.213, +2.068]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | role_sub_exante   |     2314 | -0.45 [-2.61, +1.70]                                   | -0.222 [-0.623, +0.193]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | starters          |     4397 | +3.45 [+1.40, +5.43]                                   | +0.959 [+0.363, +1.595]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   2 | subs              |     2425 | -3.61 [-5.94, -1.25]                                   | -0.911 [-1.421, -0.377]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | all               |     6629 | +0.66 [-0.98, +2.35]                                   | +0.197 [-0.236, +0.658]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | newcomers         |     1177 | +1.08 [-2.04, +3.89]                                   | +0.453 [-0.136, +1.039]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | role_mixed_exante |     2144 | +0.48 [-2.78, +3.86]                                   | +0.077 [-0.661, +0.814]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | role_start_exante |     2210 | +2.31 [-0.31, +5.10]                                   | +0.819 [-0.157, +1.821]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | role_sub_exante   |     2275 | -0.77 [-2.65, +1.10]                                   | -0.293 [-0.643, +0.061]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | starters          |     4279 | +3.04 [+1.11, +4.92]                                   | +0.813 [+0.217, +1.426]    |
| best fixed α (raw, E4) vs (iii) v2_long b=0                      |   3 | subs              |     2350 | -3.67 [-6.09, -1.24]                                   | -0.924 [-1.457, -0.387]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | all               |     7009 | -0.69 [-2.82, +1.56]                                   | -0.272 [-0.939, +0.383]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | newcomers         |     1227 | +0.14 [-1.58, +1.88]                                   | +0.025 [-0.339, +0.411]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | role_mixed_exante |     2245 | +3.02 [-0.41, +6.52]                                   | +0.897 [+0.048, +1.817]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | role_start_exante |     2428 | -7.11 [-10.83, -3.43]                                  | -2.341 [-3.604, -1.053]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | role_sub_exante   |     2336 | +2.43 [-0.62, +5.44]                                   | +0.755 [+0.114, +1.418]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | starters          |     4516 | -3.86 [-6.87, -0.93]                                   | -1.284 [-2.151, -0.434]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   1 | subs              |     2493 | +5.07 [+2.75, +7.52]                                   | +1.562 [+1.005, +2.135]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | all               |     6822 | -0.97 [-3.09, +1.25]                                   | -0.249 [-0.834, +0.339]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | newcomers         |     1203 | -0.13 [-1.57, +1.30]                                   | -0.048 [-0.379, +0.247]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | role_mixed_exante |     2192 | +2.56 [-1.50, +6.42]                                   | +0.800 [-0.236, +1.773]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | role_start_exante |     2316 | -6.55 [-9.80, -3.08]                                   | -2.070 [-3.194, -0.830]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | role_sub_exante   |     2314 | +1.29 [-1.50, +4.18]                                   | +0.578 [+0.039, +1.121]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | starters          |     4397 | -4.15 [-7.14, -1.09]                                   | -1.235 [-2.034, -0.389]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   2 | subs              |     2425 | +4.80 [+2.32, +7.16]                                   | +1.537 [+0.997, +2.048]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | all               |     6629 | -0.56 [-3.04, +2.08]                                   | -0.079 [-0.699, +0.570]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | newcomers         |     1177 | -0.11 [-1.65, +1.45]                                   | -0.007 [-0.353, +0.313]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | role_mixed_exante |     2144 | +0.83 [-3.91, +5.40]                                   | +0.428 [-0.678, +1.512]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | role_start_exante |     2210 | -4.65 [-8.21, -0.88]                                   | -1.503 [-2.534, -0.369]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | role_sub_exante   |     2275 | +2.10 [-0.97, +5.10]                                   | +0.828 [+0.228, +1.421]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | starters          |     4279 | -3.26 [-6.49, +0.22]                                   | -0.920 [-1.729, -0.087]    |
| (iii) v2_long b=0 vs (ii) v2_short                               |   3 | subs              |     2350 | +4.34 [+1.72, +7.00]                                   | +1.453 [+0.865, +2.037]    |
| (ii) v2_short vs (i) base rate                                   |   1 | all               |     7009 | -38.20 [-44.74, -31.70]                                | -9.155 [-11.209, -7.235]   |
| (ii) v2_short vs (i) base rate                                   |   1 | newcomers         |     1227 | -32.94 [-43.60, -21.89]                                | -5.973 [-8.331, -3.559]    |
| (ii) v2_short vs (i) base rate                                   |   1 | role_mixed_exante |     2245 | -24.82 [-33.59, -16.44]                                | -4.362 [-6.734, -2.161]    |
| (ii) v2_short vs (i) base rate                                   |   1 | role_start_exante |     2428 | -58.21 [-74.77, -44.13]                                | -17.195 [-22.791, -12.361] |
| (ii) v2_short vs (i) base rate                                   |   1 | role_sub_exante   |     2336 | -30.26 [-36.36, -24.22]                                | -5.404 [-6.644, -4.203]    |
| (ii) v2_short vs (i) base rate                                   |   1 | starters          |     4516 | -45.40 [-54.15, -36.29]                                | -12.605 [-15.570, -9.777]  |
| (ii) v2_short vs (i) base rate                                   |   1 | subs              |     2493 | -25.15 [-31.07, -19.05]                                | -2.904 [-4.115, -1.595]    |
| (ii) v2_short vs (i) base rate                                   |   2 | all               |     6822 | -37.58 [-44.16, -30.64]                                | -9.123 [-11.116, -7.089]   |
| (ii) v2_short vs (i) base rate                                   |   2 | newcomers         |     1203 | -31.91 [-43.79, -20.40]                                | -5.906 [-8.400, -3.481]    |
| (ii) v2_short vs (i) base rate                                   |   2 | role_mixed_exante |     2192 | -25.08 [-34.78, -15.62]                                | -5.016 [-7.747, -2.410]    |
| (ii) v2_short vs (i) base rate                                   |   2 | role_start_exante |     2316 | -59.54 [-75.58, -44.19]                                | -17.469 [-23.069, -12.484] |
| (ii) v2_short vs (i) base rate                                   |   2 | role_sub_exante   |     2314 | -27.44 [-33.30, -21.47]                                | -4.659 [-5.861, -3.491]    |
| (ii) v2_short vs (i) base rate                                   |   2 | starters          |     4397 | -45.76 [-55.17, -36.55]                                | -12.872 [-15.955, -9.881]  |
| (ii) v2_short vs (i) base rate                                   |   2 | subs              |     2425 | -22.75 [-29.16, -16.47]                                | -2.324 [-3.657, -1.038]    |
| (ii) v2_short vs (i) base rate                                   |   3 | all               |     6629 | -36.83 [-43.76, -29.93]                                | -8.906 [-11.124, -6.853]   |
| (ii) v2_short vs (i) base rate                                   |   3 | newcomers         |     1177 | -31.82 [-44.29, -19.71]                                | -5.794 [-8.330, -3.369]    |
| (ii) v2_short vs (i) base rate                                   |   3 | role_mixed_exante |     2144 | -23.77 [-35.19, -13.17]                                | -4.570 [-7.593, -1.802]    |
| (ii) v2_short vs (i) base rate                                   |   3 | role_start_exante |     2210 | -60.39 [-76.40, -45.01]                                | -17.696 [-23.348, -12.469] |
| (ii) v2_short vs (i) base rate                                   |   3 | role_sub_exante   |     2275 | -26.26 [-32.17, -19.76]                                | -4.453 [-5.686, -3.126]    |
| (ii) v2_short vs (i) base rate                                   |   3 | starters          |     4279 | -46.82 [-56.34, -37.15]                                | -13.091 [-16.305, -10.081] |
| (ii) v2_short vs (i) base rate                                   |   3 | subs              |     2350 | -18.64 [-24.90, -11.97]                                | -1.285 [-2.732, +0.138]    |

### Per-seed paired CIs, chosen vs v2_short (all players, Δlog loss ×1000)

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| C_w8_g0.95_frozen_s0 | -0.64 [-2.79, +1.55] | -0.94 [-3.08, +1.27] | -0.58 [-3.00, +2.02] |
| C_w8_g0.95_frozen_s1 | -0.69 [-2.82, +1.56] | -0.97 [-3.09, +1.25] | -0.56 [-3.04, +2.08] |
| C_w8_g0.95_frozen_s2 | -0.69 [-2.82, +1.56] | -0.97 [-3.09, +1.25] | -0.56 [-3.04, +2.08] |
| C_w8_g0.95_frozen_s3 | -0.69 [-2.82, +1.56] | -0.97 [-3.09, +1.25] | -0.56 [-3.04, +2.08] |
| C_w8_g0.95_frozen_s4 | -0.56 [-2.72, +1.67] | -0.86 [-2.99, +1.37] | -0.47 [-2.96, +2.15] |

### Per-seed paired CIs, chosen vs v2_long b=0

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| C_w8_g0.95_frozen_s0 | +0.05 [-0.18, +0.28] | +0.02 [-0.18, +0.23] | -0.01 [-0.22, +0.19] |
| C_w8_g0.95_frozen_s1 | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| C_w8_g0.95_frozen_s2 | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| C_w8_g0.95_frozen_s3 | +0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| C_w8_g0.95_frozen_s4 | +0.12 [-0.00, +0.25] | +0.10 [-0.01, +0.23] | +0.09 [-0.03, +0.22] |

### Per-seed paired CIs, chosen vs current live (E4 seed 0)

| model                | 1                    | 2                    | 3                    |
|:---------------------|:---------------------|:---------------------|:---------------------|
| C_w8_g0.95_frozen_s0 | -2.63 [-4.44, -0.88] | -3.09 [-5.01, -1.20] | -2.71 [-4.73, -0.64] |
| C_w8_g0.95_frozen_s1 | -2.67 [-4.46, -0.93] | -3.11 [-5.01, -1.22] | -2.70 [-4.77, -0.60] |
| C_w8_g0.95_frozen_s2 | -2.67 [-4.46, -0.93] | -3.11 [-5.01, -1.22] | -2.70 [-4.77, -0.60] |
| C_w8_g0.95_frozen_s3 | -2.67 [-4.46, -0.93] | -3.11 [-5.01, -1.22] | -2.70 [-4.77, -0.60] |
| C_w8_g0.95_frozen_s4 | -2.55 [-4.33, -0.85] | -3.01 [-4.90, -1.13] | -2.61 [-4.66, -0.56] |

## Mean p vs observed rate, h=1 (RL: mean over seeds), all and by ex-ante role

| group                  | all              | role_sub_exante   | role_mixed_exante   | role_start_exante   |
|:-----------------------|:-----------------|:------------------|:--------------------|:--------------------|
| A_w8_g0.9_frozen       | 0.1333 vs 0.1228 | 0.0851 vs 0.0771  | 0.1179 vs 0.0976    | 0.1940 vs 0.1903    |
| A_w8_g0.9_online       | 0.1318 vs 0.1228 | 0.0829 vs 0.0771  | 0.1165 vs 0.0976    | 0.1931 vs 0.1903    |
| B_w3_g0.8_frozen       | 0.1254 vs 0.1228 | 0.0796 vs 0.0771  | 0.1107 vs 0.0976    | 0.1830 vs 0.1903    |
| B_w3_g0.8_online       | 0.1243 vs 0.1228 | 0.0789 vs 0.0771  | 0.1096 vs 0.0976    | 0.1816 vs 0.1903    |
| C_w8_g0.95_frozen      | 0.1351 vs 0.1228 | 0.0865 vs 0.0771  | 0.1192 vs 0.0976    | 0.1966 vs 0.1903    |
| C_w8_g0.95_online      | 0.1340 vs 0.1228 | 0.0860 vs 0.0771  | 0.1179 vs 0.0976    | 0.1951 vs 0.1903    |
| a_base_rate            | 0.1289 vs 0.1228 | 0.1289 vs 0.0771  | 0.1289 vs 0.0976    | 0.1289 vs 0.1903    |
| c_pooled_lr_v1         | 0.1307 vs 0.1228 | 0.0846 vs 0.0771  | 0.1137 vs 0.0976    | 0.1908 vs 0.1903    |
| e4_w3_g0.8_frozen      | 0.1226 vs 0.1228 | 0.0751 vs 0.0771  | 0.1095 vs 0.0976    | 0.1803 vs 0.1903    |
| e4_w3_g0.8_online      | 0.1235 vs 0.1228 | 0.0746 vs 0.0771  | 0.1116 vs 0.0976    | 0.1817 vs 0.1903    |
| fixed_centred_a0.05_w3 | 0.1377 vs 0.1228 | 0.0860 vs 0.0771  | 0.1214 vs 0.0976    | 0.2025 vs 0.1903    |
| fixed_raw_a0.05_w3     | 0.1272 vs 0.1228 | 0.0767 vs 0.0771  | 0.1117 vs 0.0976    | 0.1901 vs 0.1903    |
| v2_long_b0             | 0.1353 vs 0.1228 | 0.0866 vs 0.0771  | 0.1196 vs 0.0976    | 0.1968 vs 0.1903    |
| v2_short               | 0.1297 vs 0.1228 | 0.0827 vs 0.0771  | 0.1140 vs 0.0976    | 0.1895 vs 0.1903    |

## Absolute metrics (all players; RL seed 0 only — all seeds are in the CSVs)

| model                  |   h |    n | log loss                |   Brier |   mean p |   rate |    ECE |
|:-----------------------|----:|-----:|:------------------------|--------:|---------:|-------:|-------:|
| A_w8_g0.9_frozen_s0    |   1 | 7009 | 0.3337 [0.3224, 0.3452] |  0.0983 |   0.1343 | 0.1228 | 0.0136 |
| A_w8_g0.9_online_s0    |   1 | 7009 | 0.3356 [0.3235, 0.3477] |  0.0989 |   0.1325 | 0.1228 | 0.013  |
| B_w3_g0.8_frozen_s0    |   1 | 7009 | 0.3346 [0.3228, 0.3463] |  0.0987 |   0.1303 | 0.1228 | 0.0115 |
| B_w3_g0.8_online_s0    |   1 | 7009 | 0.3347 [0.3228, 0.3467] |  0.0988 |   0.1287 | 0.1228 | 0.0119 |
| C_w8_g0.95_frozen_s0   |   1 | 7009 | 0.3339 [0.3225, 0.3453] |  0.0984 |   0.1345 | 0.1228 | 0.014  |
| C_w8_g0.95_online_s0   |   1 | 7009 | 0.3347 [0.3228, 0.3464] |  0.0986 |   0.1316 | 0.1228 | 0.011  |
| a_base_rate            |   1 | 7009 | 0.3727 [0.3612, 0.3844] |  0.1078 |   0.1289 | 0.1228 | 0.006  |
| c_pooled_lr_v1         |   1 | 7009 | 0.3346 [0.3227, 0.3466] |  0.0987 |   0.1307 | 0.1228 | 0.0117 |
| e4_w3_g0.8_frozen_s0   |   1 | 7009 | 0.3365 [0.3244, 0.3486] |  0.0989 |   0.1231 | 0.1228 | 0.0148 |
| e4_w3_g0.8_online_s0   |   1 | 7009 | 0.3359 [0.3238, 0.3481] |  0.0989 |   0.1264 | 0.1228 | 0.0126 |
| fixed_centred_a0.05_w3 |   1 | 7009 | 0.3354 [0.3237, 0.3472] |  0.0991 |   0.1377 | 0.1228 | 0.0174 |
| fixed_raw_a0.05_w3     |   1 | 7009 | 0.3350 [0.3228, 0.3474] |  0.0987 |   0.1272 | 0.1228 | 0.0137 |
| v2_long_b0             |   1 | 7009 | 0.3338 [0.3226, 0.3452] |  0.0984 |   0.1353 | 0.1228 | 0.0148 |
| v2_short               |   1 | 7009 | 0.3345 [0.3227, 0.3465] |  0.0986 |   0.1297 | 0.1228 | 0.009  |
| A_w8_g0.9_frozen_s0    |   2 | 6822 | 0.3352 [0.3239, 0.3466] |  0.0988 |   0.1354 | 0.1234 | 0.0133 |
| A_w8_g0.9_online_s0    |   2 | 6822 | 0.3369 [0.3248, 0.3488] |  0.0993 |   0.1335 | 0.1234 | 0.0112 |
| B_w3_g0.8_frozen_s0    |   2 | 6822 | 0.3363 [0.3247, 0.3482] |  0.0992 |   0.1314 | 0.1234 | 0.0114 |
| B_w3_g0.8_online_s0    |   2 | 6822 | 0.3363 [0.3245, 0.3484] |  0.0993 |   0.1298 | 0.1234 | 0.0105 |
| C_w8_g0.95_frozen_s0   |   2 | 6822 | 0.3353 [0.3241, 0.3467] |  0.0988 |   0.1355 | 0.1234 | 0.0135 |
| C_w8_g0.95_online_s0   |   2 | 6822 | 0.3361 [0.3243, 0.3479] |  0.0991 |   0.1326 | 0.1234 | 0.0104 |
| a_base_rate            |   2 | 6822 | 0.3738 [0.3627, 0.3853] |  0.1082 |   0.1289 | 0.1234 | 0.0055 |
| c_pooled_lr_v1         |   2 | 6822 | 0.3363 [0.3245, 0.3484] |  0.0991 |   0.1314 | 0.1234 | 0.0107 |
| e4_w3_g0.8_frozen_s0   |   2 | 6822 | 0.3384 [0.3260, 0.3511] |  0.0995 |   0.1239 | 0.1234 | 0.0164 |
| e4_w3_g0.8_online_s0   |   2 | 6822 | 0.3374 [0.3251, 0.3500] |  0.0993 |   0.1272 | 0.1234 | 0.0139 |
| fixed_centred_a0.05_w3 |   2 | 6822 | 0.3368 [0.3252, 0.3486] |  0.0995 |   0.1386 | 0.1234 | 0.0152 |
| fixed_raw_a0.05_w3     |   2 | 6822 | 0.3362 [0.3241, 0.3484] |  0.0991 |   0.1282 | 0.1234 | 0.0111 |
| v2_long_b0             |   2 | 6822 | 0.3353 [0.3241, 0.3466] |  0.0988 |   0.1364 | 0.1234 | 0.0143 |
| v2_short               |   2 | 6822 | 0.3363 [0.3244, 0.3483] |  0.0991 |   0.1307 | 0.1234 | 0.0102 |
| A_w8_g0.9_frozen_s0    |   3 | 6629 | 0.3360 [0.3235, 0.3483] |  0.0991 |   0.1363 | 0.1232 | 0.0135 |
| A_w8_g0.9_online_s0    |   3 | 6629 | 0.3375 [0.3242, 0.3507] |  0.0995 |   0.1344 | 0.1232 | 0.0123 |
| B_w3_g0.8_frozen_s0    |   3 | 6629 | 0.3374 [0.3246, 0.3503] |  0.0995 |   0.1324 | 0.1232 | 0.0154 |
| B_w3_g0.8_online_s0    |   3 | 6629 | 0.3376 [0.3245, 0.3507] |  0.0996 |   0.1307 | 0.1232 | 0.0146 |
| C_w8_g0.95_frozen_s0   |   3 | 6629 | 0.3361 [0.3236, 0.3484] |  0.0991 |   0.1364 | 0.1232 | 0.0136 |
| C_w8_g0.95_online_s0   |   3 | 6629 | 0.3366 [0.3237, 0.3493] |  0.0993 |   0.1335 | 0.1232 | 0.0118 |
| a_base_rate            |   3 | 6629 | 0.3735 [0.3610, 0.3850] |  0.1081 |   0.1288 | 0.1232 | 0.0056 |
| c_pooled_lr_v1         |   3 | 6629 | 0.3368 [0.3235, 0.3500] |  0.0992 |   0.1324 | 0.1232 | 0.0101 |
| e4_w3_g0.8_frozen_s0   |   3 | 6629 | 0.3388 [0.3248, 0.3525] |  0.0996 |   0.1247 | 0.1232 | 0.0178 |
| e4_w3_g0.8_online_s0   |   3 | 6629 | 0.3381 [0.3244, 0.3516] |  0.0995 |   0.128  | 0.1232 | 0.0158 |
| fixed_centred_a0.05_w3 |   3 | 6629 | 0.3374 [0.3247, 0.3502] |  0.0997 |   0.1394 | 0.1232 | 0.0173 |
| fixed_raw_a0.05_w3     |   3 | 6629 | 0.3368 [0.3233, 0.3499] |  0.0993 |   0.1291 | 0.1232 | 0.0152 |
| v2_long_b0             |   3 | 6629 | 0.3361 [0.3236, 0.3484] |  0.0991 |   0.1373 | 0.1232 | 0.0146 |
| v2_short               |   3 | 6629 | 0.3367 [0.3234, 0.3498] |  0.0992 |   0.1314 | 0.1232 | 0.0094 |

## Action distribution by role (state role bucket; share α=0 and mean α), evaluation season

|                          |   all: α=0 |   all: mean α |   mostly sub: α=0 |   mostly sub: mean α |   mixed: α=0 |   mixed: mean α |   mostly starts: α=0 |   mostly starts: mean α |   all: α=0.4 |
|:-------------------------|-----------:|--------------:|------------------:|---------------------:|-------------:|----------------:|---------------------:|------------------------:|-------------:|
| ('A', 8, 0.9, 'frozen')  |      0.91  |         0.01  |             0.941 |                0.009 |        0.911 |           0.009 |                0.884 |                   0.011 |        0.007 |
| ('A', 8, 0.9, 'online')  |      0.793 |         0.032 |             0.813 |                0.031 |        0.788 |           0.03  |                0.782 |                   0.035 |        0.034 |
| ('B', 3, 0.8, 'frozen')  |      0.361 |         0.096 |             0.283 |                0.095 |        0.326 |           0.112 |                0.461 |                   0.08  |        0.1   |
| ('B', 3, 0.8, 'online')  |      0.352 |         0.102 |             0.286 |                0.104 |        0.335 |           0.116 |                0.423 |                   0.086 |        0.108 |
| ('C', 8, 0.95, 'frozen') |      0.98  |         0.001 |             0.997 |                0     |        0.95  |           0.003 |                0.998 |                   0     |        0     |
| ('C', 8, 0.95, 'online') |      0.848 |         0.024 |             0.882 |                0.02  |        0.818 |           0.027 |                0.854 |                   0.025 |        0.031 |
| ('e4', 3, 0.8, 'frozen') |      0.412 |         0.088 |             0.367 |                0.089 |        0.402 |           0.102 |                0.459 |                   0.071 |        0.092 |
| ('e4', 3, 0.8, 'online') |      0.392 |         0.092 |             0.341 |                0.093 |        0.399 |           0.104 |                0.426 |                   0.079 |        0.095 |

## Mean b and mean p (evaluation rows, all h; mean over seeds)

| arm   |   W |   gamma | mode   |   mean b |   share b≠0 |   mean b (h=1) |   mean p h=1 |   mean b seed sd |
|:------|----:|--------:|:-------|---------:|------------:|---------------:|-------------:|-----------------:|
| A     |   8 |    0.9  | frozen |  -0.0243 |      0.2059 |        -0.0249 |       0.1333 |           0.0222 |
| A     |   8 |    0.9  | online |  -0.059  |      0.5117 |        -0.0605 |       0.1318 |           0.0168 |
| B     |   3 |    0.8  | frozen |  -0.1421 |      0.9011 |        -0.1443 |       0.1254 |           0.0395 |
| B     |   3 |    0.8  | online |  -0.1539 |      0.9256 |        -0.1565 |       0.1243 |           0.0378 |
| C     |   8 |    0.95 | frozen |  -0.0029 |      0.0635 |        -0.0029 |       0.1351 |           0.0042 |
| C     |   8 |    0.95 | online |  -0.03   |      0.4737 |        -0.0311 |       0.134  |           0.0172 |
| e4    |   3 |    0.8  | frozen |  -0.1941 |      0.8639 |        -0.197  |       0.1226 |           0.056  |
| e4    |   3 |    0.8  | online |  -0.1874 |      0.8956 |        -0.1903 |       0.1235 |           0.0406 |
