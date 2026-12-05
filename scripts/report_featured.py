#!/usr/bin/env python3
"""Featured-20 slice report (D6, frozen list data/featured/featured20.csv).

Re-slices predictions that the Phase 2c 2026-27 checks already scored; nothing is
refit and no new 2026-27 row is scored. GW1–11 are "seen once" (Phase 2b's check),
GW12–13 were untouched until the 2026-12-05 check. The list was frozen from
Wikipedia pageviews (Aug 1 – Nov 29), not from outcomes.

    .venv/bin/python scripts/report_featured.py
      -> reports/featured20_2627.md, featured20_2627_metrics.csv,
         featured20_2627_players.csv, featured20_2627_players.png,
         featured20_2627_reliability.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as EV  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC, REPORTS = ROOT / "data" / "processed", ROOT / "reports"
BLOCKS = {"GW1–11 (seen once)": ("preds_p2c_2627_gw1-11.parquet", range(1, 12)),
          "GW12–13 (untouched)": ("preds_p2c_2627_gw12-13.parquet", range(12, 14))}
MODELS = {"a_base_rate": "(i) base rate",
          "v2_short": "(ii) v2_short",
          "v2_long_b0": "(iii) v2_long b=0 (supervised)",
          "e4_w3_g0.8_frozen_s0": "D14 live (E4 seed 0)",
          "C_w8_g0.95_frozen_s0": "D15 live (Phase 2c C seed 0)"}
LIVE, REF = "C_w8_g0.95_frozen_s0", "v2_long_b0"
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def load(lab: pd.DataFrame) -> pd.DataFrame:
    """Each file also carries predictions for earlier rounds (the agent replays the season); keep only the rounds
    that file's check scored, so every row comes from exactly one check."""
    rounds = lab[EV.KEY + ["round"]]
    out = []
    for block, (fn, rr) in BLOCKS.items():
        d = pd.read_parquet(PROC / fn)
        d = d[d["model"].isin(MODELS)].merge(rounds, on=EV.KEY)
        out.append(d[d["round"].isin(rr)].drop(columns="round").assign(block=block))
    return pd.concat(out, ignore_index=True)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    fz = pd.read_csv(ROOT / "data" / "featured" / "featured20.csv")
    codes = set(fz["code"].astype(int))
    lab = EV.labels(featured=codes)
    lab = lab[lab["season"] == "2026-27"]
    preds = load(lab)
    slices = {"all": EV.SLICES["all"], "featured20": EV.SLICES["featured20"]}

    res = []
    for block in [*BLOCKS, "GW1–13 combined"]:
        p = preds if block.startswith("GW1–13") else preds[preds["block"] == block]
        r = EV.evaluate(p.drop(columns="block"), ref=REF, lab=lab, slices=slices, B=2000)
        res.append(r.assign(block=block))
    res = pd.concat(res, ignore_index=True)
    res.to_csv(REPORTS / "featured20_2627_metrics.csv", index=False)

    # per-player: live model, h=1, GW1-13
    h1 = preds[(preds["model"] == LIVE) & (preds["horizon"] == 1)].merge(lab, on=EV.KEY)
    h1 = h1[h1["featured"]]
    pl = (h1.groupby("code").agg(apps=("y", "size"), scored=("y", "sum"), expected=("p", "sum"), mean_p=("p", "mean"))
          .reset_index().merge(fz[["code", "rank", "web_name", "team", "position"]], on="code")
          .sort_values("rank"))
    pl.to_csv(REPORTS / "featured20_2627_players.csv", index=False)

    # plot 1: expected vs actual scoring games per featured player
    fig, ax = plt.subplots(figsize=(7.2, 7.4), dpi=150)
    style(ax)
    y = np.arange(len(pl))[::-1]
    for yi, e, s in zip(y, pl["expected"], pl["scored"]):
        ax.plot([e, s], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(pl["scored"], y, s=80, color=ORANGE, zorder=3, edgecolor="white", lw=2, label="Actual games with a goal")
    ax.scatter(pl["expected"], y, s=40, color=BLUE, zorder=4, edgecolor="white", lw=1.5, label="Expected (sum of forecast p)")
    ax.set_yticks(y, [f"{n} ({t})  {a} apps" for n, t, a in zip(pl["web_name"], pl["team"], pl["apps"])], color=INK, fontsize=9)
    ax.set_xlabel("Games with ≥1 goal, 2026-27 GW1–13", color=INK2)
    fig.suptitle("Featured 20: expected vs actual scoring games, 2026-27 GW1–13\n"
                 "Live configuration (Phase 2c, h = 1), backtest. GW1–11 seen once, GW12–13 untouched.",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(REPORTS / "featured20_2627_players.png")
    plt.close(fig)

    # plot 2: reliability, featured vs all, live model h=1 GW1-13 (two panels, one series each)
    allh1 = preds[(preds["model"] == LIVE) & (preds["horizon"] == 1)].merge(lab, on=EV.KEY)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=150, sharex=True, sharey=True)
    for ax, (name, d) in zip(axes, [("All MID/FWD", allh1), ("Featured 20", allh1[allh1["featured"]])]):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        rel = EV.reliability(d["y"], d["p"]).dropna(subset=["mean_p"])
        ax.plot([0, .6], [0, .6], color=INK2, lw=1, ls="--", zorder=1)
        ax.errorbar(rel["mean_p"], rel["observed"], yerr=[rel["observed"] - rel["obs_lo"], rel["obs_hi"] - rel["observed"]],
                    fmt="o", color=BLUE, ms=6, lw=2, capsize=0, mec="white", mew=1.5, zorder=3)
        for _, r in rel.iterrows():
            ax.annotate(f"n={r['n']}", (r["mean_p"], min(r["obs_hi"], .97)), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=7.5, color=INK2)
        ax.set_title(f"{name} ({len(d)} appearances)", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Forecast p (bin mean)", color=INK2)
    axes[0].set_ylabel("Observed scoring rate (95% Wilson)", color=INK2)
    axes[0].set_xlim(0, .62); axes[0].set_ylim(0, 1.02)
    fig.suptitle("Calibration, live configuration, h = 1, 2026-27 GW1–13", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(REPORTS / "featured20_2627_reliability.png")
    plt.close(fig)

    # markdown
    t = res[res["model"] != REF].copy()
    t["model"] = t["model"].map(MODELS)
    rows = []
    for _, r in t.iterrows():
        rows.append({"block": r["block"], "h": r["horizon"], "slice": r["slice"], "n": r["n"], "GWs": r["gws"],
                     "model": r["model"], "rate": f"{r['rate']:.3f}", "mean_p": f"{r['mean_p']:.3f}",
                     "Δlog loss ×1000 vs v2_long b=0 [95% CI]":
                         f"{r['d_logloss'] * 1000:+.2f} [{r['d_logloss_lo'] * 1000:+.2f}, {r['d_logloss_hi'] * 1000:+.2f}]",
                     "log loss": f"{r['logloss']:.4f}"})
    tab = pd.DataFrame(rows).sort_values(["block", "slice", "h", "model"])
    tot = pl[["apps", "scored", "expected"]].sum()
    md = [
        "# Featured 20 — 2026-27 slice report",
        "",
        f"Frozen list: `data/featured/featured20.csv` (frozen {fz['frozen_at'].iloc[0]}, pageview window {fz['window'].iloc[0]}). "
        "Selected by popularity, not outcomes. Small, caveated slice (D6): models train and are judged on all MID/FWD.",
        "",
        "This re-slices predictions already scored by the Phase 2c 2026-27 checks; nothing is refit and no row is newly scored. "
        "Reference = (iii) v2_long b=0, the supervised model. Negative Δ = better than it. CIs are gameweek-cluster bootstraps: "
        "**with only 2 gameweeks (GW12–13) the CIs are not meaningful**; the combined GW1–13 block (13 gameweeks) is the one to read.",
        "",
        "Note: the published GW12 forecast came from the D14 card and GW13 onwards from D15. These rows are backtests of each "
        "configuration on every GW, not the archive rows.",
        "",
        f"Featured 20, live configuration, h = 1, GW1–13: {int(tot['apps'])} appearances, {int(tot['scored'])} with a goal, "
        f"{tot['expected']:.1f} expected (sum of p).",
        "",
        tab.to_markdown(index=False),
        "",
        "## Per player (live configuration, h = 1, GW1–13)",
        "",
        pl[["rank", "web_name", "team", "position", "apps", "scored", "expected", "mean_p"]]
        .round({"expected": 2, "mean_p": 3}).to_markdown(index=False),
        "",
        "![expected vs actual](featured20_2627_players.png)",
        "",
        "![reliability](featured20_2627_reliability.png)",
        "",
    ]
    (REPORTS / "featured20_2627.md").write_text("\n".join(md))
    print("\n".join(md[:12]))
    print(tab[tab["block"] == "GW1–13 combined"].to_string(index=False))


if __name__ == "__main__":
    main()
