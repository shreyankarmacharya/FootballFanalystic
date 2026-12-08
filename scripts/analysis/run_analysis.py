"""Fit the model, reshuffle the matches and run the extra checks (see docs/method.md).
Writes results/results.json, and the reshuffles and residuals to data/analysis/."""
import json
import numpy as np
import pandas as pd
import common as c
import model as m

d = pd.read_csv(c.SAMPLE)
assert len(d) == c.EXPECTED_N
w = d.minutes.to_numpy()

# Main answer and the two supporting bars, all from the same reshuffled matches
X = m.design(d)
ys = ["y", "y_dribble_led", "y_other"]
b = {v: m.wls(X, d[v].to_numpy(), w)[-1] for v in ys}
normal = np.average(d.y, weights=w)
bb, bn = m.bootstrap(d, ys)
boot_pct = c.PER_DRIBBLES * bb / bn[:, [0]] * 100
main = m.summarise(b["y"], normal, boot_pct[:, 0], len(d))
bars = {}
for k, v in enumerate(ys[1:], start=1):
    r = m.summarise(b[v], normal, boot_pct[:, k], len(d))
    del r["verdict"]  # the two parts get no verdict of their own
    bars[v.removeprefix("y_")] = r
gap = abs(bars["dribble_led"]["answer_pct"] + bars["other"]["answer_pct"] - main["answer_pct"])
gap_boot = np.abs(boot_pct[:, 1] + boot_pct[:, 2] - boot_pct[:, 0]).max()
assert gap < 1e-9 and gap_boot < 1e-9
pd.DataFrame({"reshuffle": np.arange(1, c.N_BOOT + 1), "answer_total_pct": boot_pct[:, 0],
              "answer_dribble_led_pct": boot_pct[:, 1], "answer_other_pct": boot_pct[:, 2],
              "b_total": bb[:, 0], "normal_total": bn[:, 0]}).to_csv(c.BOOT, index=False)

# Extra checks
checks = {
    "without_70284": m.run(d[d.match_id != c.OVERRIDE_MATCH]),
    "without_adjustments": m.run(d, adjust=False),
    "including_set_pieces": m.run(d, y="y_incl_set_pieces"),
}
loso = {s: m.run(d[d.season != s]) for s in c.SEASONS}
answers = {s: r["answer_pct"] for s, r in loso.items()}
lo_s, hi_s = min(answers, key=answers.get), max(answers, key=answers.get)
loso_summary = {
    "n_runs": len(loso),
    "lowest_answer_pct": answers[lo_s], "lowest_answer_season_left_out": lo_s,
    "highest_answer_pct": answers[hi_s], "highest_answer_season_left_out": hi_s,
    "lowest_range_low_pct": min(r["range_low_pct"] for r in loso.values()),
    "highest_range_high_pct": max(r["range_high_pct"] for r in loso.values()),
    "verdict_counts": pd.Series([r["verdict"] for r in loso.values()]).value_counts().to_dict(),
    "seasons_by_verdict": {v: [s for s in loso if loso[s]["verdict"] == v]
                           for v in sorted({r["verdict"] for r in loso.values()})},
}

# Dots: residuals of x and y after season, home and opponent strength
X0 = m.design(d, with_x=False)
rx = d.x.to_numpy() - X0 @ m.wls(X0, d.x.to_numpy(), w)
ry = d.y.to_numpy() - X0 @ m.wls(X0, d.y.to_numpy(), w)
icpt, slope = m.wls(np.column_stack([np.ones(len(d)), rx]), ry, w)
assert abs(slope - b["y"]) < 1e-9 and abs(icpt) < 1e-9
pd.DataFrame({"match_id": d.match_id, "season": d.season, "minutes": w, "x_residual": rx,
              "y_residual": ry}).to_csv(c.OUT_DATA / "residuals.csv", index=False)

results = {
    "provenance": {
        "inputs_sha256": {str(p.relative_to(c.ROOT)): c.sha256(p)
                          for p in (c.MATCHES, c.OVERRIDES, c.MEASURES, c.OPPONENT)},
        "sample_sha256": c.sha256(c.SAMPLE),
        "scripts": {"sample": "scripts/analysis/build_sample.py",
                    "all results": "scripts/analysis/run_analysis.py (functions in model.py)",
                    "verification": "scripts/analysis/verify.py"},
        "numpy": np.__version__, "pandas": pd.__version__,
    },
    "settings": {"n_reshuffles": c.N_BOOT, "seed": c.SEED, "percentiles": list(c.PCTS),
                 "per_dribbles_per90": c.PER_DRIBBLES, "threshold_pct": c.THRESHOLD,
                 "min_minutes": c.MIN_MINUTES, "n_luck_lines": c.N_LUCK},
    "sample": {**json.loads((c.OUT_DATA / "sample_flow.json").read_text()),
               "expected": c.EXPECTED_N, "n_seasons": int(d.season.nunique()),
               "home_matches": int(d.home.sum()), "away_matches": int((1 - d.home).sum()),
               "per_season": d.groupby("season").size().to_dict(),
               "override_match_minutes": float(d.loc[d.match_id == c.OVERRIDE_MATCH, "minutes"].iloc[0]),
               "minutes_min": float(w.min()), "minutes_max": float(w.max())},
    "main": main,
    "checks": checks,
    "leave_one_season_out": loso,
    "leave_one_season_out_summary": loso_summary,
    "supporting_bars": bars,
    "internal_checks": {"bars_sum_gap_pct": float(gap), "bars_sum_gap_max_in_reshuffles_pct": float(gap_boot),
                        "residual_line_slope": float(slope), "residual_line_intercept": float(icpt),
                        "residual_slope_minus_b": float(slope - b["y"])},
}
c.OUT_RESULTS.mkdir(parents=True, exist_ok=True)
c.RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False))
for k, r in {"main": main, **checks, **bars, **loso}.items():
    print(f"{k:22s} n={r['n_matches']} {r['answer_pct']:+.3f} [{r['range_low_pct']:+.3f}, {r['range_high_pct']:+.3f}] {r.get('verdict','')}")
print(json.dumps(loso_summary, indent=1), json.dumps(results["internal_checks"], indent=1))
