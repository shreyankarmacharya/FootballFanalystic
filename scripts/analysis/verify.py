"""Re-compute results.json by a slower, separate route. Writes verification.json.
1. Point answers: statsmodels WLS with a formula.
2. Reshuffles: each reshuffled data set is really built (repeated rows) and the whole model refitted,
   for every run (the main result, both parts and all extra checks)."""
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import common as c
import model as m

res = json.loads(c.RESULTS.read_text())
d = pd.read_csv(c.SAMPLE)
out = {}


def check(name, data, ycol, expected, adjust=True, total="y"):
    data = data.reset_index(drop=True)
    f = f"{ycol} ~ C(season) + x" + (" + home + opp_ppg" if adjust else "")
    fit = smf.wls(f, data, weights=data.minutes).fit()
    w = data.minutes.to_numpy()
    normal = (data[total] * w).sum() / w.sum()
    point = 2 * fit.params["x"] / normal * 100
    X, y, t = m.design(data, adjust), data[ycol].to_numpy(), data[total].to_numpy()
    idx = m.draw_indices(data)
    season = data.season.to_numpy()
    assert (season[idx] == season).all()  # sizes kept: the rows are in season order
    slow = np.empty(c.N_BOOT)
    for k, i in enumerate(idx):
        Xi, wi = X[i], w[i]
        XtW = Xi.T * wi
        slow[k] = 2 * np.linalg.solve(XtW @ Xi, XtW @ y[i])[-1] / (wi @ t[i] / wi.sum()) * 100
    lo, hi = np.percentile(slow, [2.5, 97.5])
    diffs = [abs(point - expected["answer_pct"]), abs(lo - expected["range_low_pct"]),
             abs(hi - expected["range_high_pct"])]
    out[name] = {"n_refits": c.N_BOOT, "max_abs_difference_pct": float(max(diffs)), "pass": bool(max(diffs) < 1e-8)}
    print(name, out[name], flush=True)
    return slow


boot = pd.read_csv(c.BOOT)
for name, col, exp, bc in [("main", "y", res["main"], "answer_total_pct"),
                           ("bar_dribble_led", "y_dribble_led", res["supporting_bars"]["dribble_led"], "answer_dribble_led_pct"),
                           ("bar_other", "y_other", res["supporting_bars"]["other"], "answer_other_pct")]:
    slow = check(name, d, col, exp)
    out[name]["max_abs_difference_any_reshuffle_pct"] = float(np.abs(slow - boot[bc]).max())
    assert out[name]["max_abs_difference_any_reshuffle_pct"] < 1e-8
check("without_70284", d[d.match_id != c.OVERRIDE_MATCH], "y", res["checks"]["without_70284"])
check("without_adjustments", d, "y", res["checks"]["without_adjustments"], adjust=False)
check("including_set_pieces", d, "y_incl_set_pieces", res["checks"]["including_set_pieces"], total="y_incl_set_pieces")
for s in c.SEASONS:
    check(f"without_{s}", d[d.season != s], "y", res["leave_one_season_out"][s])

# Two parts add up to the total in every match; inputs unchanged since the run.
gap = (d.B_T2_dribble_led + d.B_T2_other - d.B_T2_total).abs().max()
same = all(c.sha256(c.ROOT / p) == h for p, h in res["provenance"]["inputs_sha256"].items())
out["data"] = {"max_parts_vs_total_gap_per_match": float(gap), "inputs_unchanged_since_run": same,
               "pass": bool(gap < 1e-9 and same)}
ok = all(v["pass"] for v in out.values())
summary = {"all_passed": ok, "n_runs_checked": len(out) - 1,
           "largest_difference_pct": max(v.get("max_abs_difference_pct", 0) for v in out.values()),
           "largest_difference_any_reshuffle_pct": max(v.get("max_abs_difference_any_reshuffle_pct", 0) for v in out.values())}
c.VERIFY.write_text(json.dumps({"summary": summary, "details": out}, indent=2))
res["verification"] = summary
c.RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(summary, out["data"])
assert ok
