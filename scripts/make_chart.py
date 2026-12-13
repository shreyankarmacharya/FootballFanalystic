"""Draw the article's chart, in a wide and a phone layout.

Reads  data/analysis/residuals.csv, manifests/fixtures-appearances.csv and results/results.json
Writes docs/chart.svg, docs/chart-phone.svg and the chart-data tables and CSV
Run:   .venv/bin/python scripts/make_chart.py
"""
import csv
import json
from datetime import date
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

PAGE, BOX, INK, INK2, MUTED = "#f2f0eb", "#fbfaf7", "#222222", "#57534d", "#625e57"
GRID, AXIS, DOT = "#dedad2", "#a9a59d", "#7b3f73"
FONT = "'Avenir Next', Avenir, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
XLIM, YLIM = (-10, 14.5), (-0.5, 1.35)
LABELLED = {69226: "Almería", 266986: "Betis"}

# Sizes and positions for each layout. Heading lines are (y, text size, colour, bold, words).
WIDE = dict(
    name="wide", file="chart.svg", size=(760, 757), plot=(96, 224.54, 638, 410), dot=4.2,
    box=(30, 64.52, 700, 126.02), tick=13.5, expected=13, hint=13, hint_drop=44, ring=7.5, label=14,
    labels={69226: (8, 30), 266986: (-12, 5)},
)
PHONE = dict(
    name="narrow", file="chart-phone.svg", size=(360, 788), plot=(48, 297.52, 300, 350), dot=3.1,
    box=(18, 70.12, 324, 157.52), tick=12.5, expected=12, hint=12, hint_drop=40, ring=6, label=13,
    labels={69226: (8, 24), 266986: (-10, 4.5)},
)


def num(value):
    """A coordinate to two decimals, without trailing zeros."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def signed(value):
    return f"{value:+.1f}".replace("-", "−")


def words(x, y, size, colour, text, bold=False):
    weight = ' font-weight="700"' if bold else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" xml:space="preserve">'
            f'<tspan fill="{colour}"{weight}>{text}</tspan></text>')


def plain(x, y, size, text, colour=MUTED, anchor=None, extra=""):
    anchor = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{colour}"{anchor}{extra}>{text}</text>'


def line(x1, y1, x2, y2, colour, width):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" stroke-width="{width}"/>'


def draw(layout, rows, main, per):
    width, height = layout["size"]
    left, top, plot_w, plot_h = layout["plot"]
    right, bottom = left + plot_w, top + plot_h

    def px(x):
        return left + (x - XLIM[0]) * plot_w / (XLIM[1] - XLIM[0])

    def py(y):
        return top + (YLIM[1] - y) * plot_h / (YLIM[1] - YLIM[0])

    estimate, low, high = (main[k] for k in ("answer_pct", "range_low_pct", "range_high_pct"))
    n = main["n_matches"]
    label = (f"Scatter plot of {n} matches. Each dot is one match, and zero on either axis means what the model "
             f"expected for that match. The dots are widely spread and the fitted line rises very slightly. For two "
             f"extra completed dribbles per 90, estimated chance creation was {estimate:.1f}% higher, with a 95% "
             f"interval from {-low:.1f}% lower to {high:.1f}% higher: a small estimate that leaves room for a slight "
             f"increase or decrease. Two matches are labelled: Almería, far to the right and just below zero, and "
             f"Betis, high up and slightly left of zero.")
    assert per == 2 and estimate > 0 > low and high > 0, "the chart wording no longer fits the results"

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="{FONT}" '
           f'data-figure="4-{layout["name"]}" class="{layout["name"]}" role="img" aria-label="{label}">',
           f'<rect width="{width}" height="{height}" fill="{PAGE}"/>']
    bx, by, bw, bh = layout["box"]
    box = f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{BOX}" stroke="{AXIS}" stroke-width="1.2"/>'

    if layout is WIDE:
        out += [words(30, 48.9, 21, INK, "Each match, compared with what was expected", True), box,
                words(48, 93.32, 13.5, INK2, "For two extra completed dribbles per 90, estimated chance creation was:"),
                words(48, 119.65, 22, INK, f"{signed(estimate)}% (95% interval: {signed(low)}% to {signed(high)}%)", True),
                words(48, 149.15, 15.5, INK, "A small estimate, with room for a slight increase or decrease.", True),
                words(48, 172.54, 13.5, MUTED, "Percentages are of his average chance creation across these matches."),
                f'<text transform="rotate(-90 20 429.54)" font-size="14" fill="{INK2}" text-anchor="middle">'
                '<tspan x="20" y="429.54">Chance creation (xG per 90),</tspan>'
                '<tspan x="20" y="447.54">compared with expected</tspan></text>']
    else:
        out += [words(18, 34.2, 18, INK, "Each match, compared with", True),
                words(18, 56.16, 18, INK, "what was expected", True), box,
                words(30, 92.12, 12.5, INK2, "For two extra completed dribbles per 90,"),
                words(30, 109.37, 12.5, INK2, "estimated chance creation was:"),
                words(30, 132.57, 17, INK, f"{signed(estimate)}% (95% interval:", True),
                words(30, 153.82, 17, INK, f"{signed(low)}% to {signed(high)}%)", True),
                words(30, 177.07, 14, INK, "A small estimate, still uncertain.", True),
                words(30, 198.39, 12.5, MUTED, "A slight increase or decrease is possible."),
                words(30, 215.64, 12.5, MUTED, "Percentages are of his average creation."),
                words(18, 253.64, 13, INK2, "↑ Chance creation (xG per 90), compared"),
                words(18, 271.58, 13, INK2, "with expected")]

    tick = layout["tick"]
    for value, text in ((-0.5, "−0.5"), (0, "0"), (0.5, "+0.5"), (1.0, "+1.0")):
        y = num(py(value))
        out += [line(left, y, num(right), y, GRID, 1),
                plain(left - 8, num(py(value) + tick * 0.35), tick, text, anchor="end",
                      extra=f' data-ty="{value}"')]
    for value, text in ((-10, "−10"), (-5, "−5"), (0, "0"), (5, "+5"), (10, "+10")):
        out.append(plain(num(px(value)), num(bottom + 8 + tick), tick, text, anchor="middle",
                         extra=f' data-tx="{value}"'))
    zero_x, zero_y = num(px(0)), num(py(0))
    out += [line(left, zero_y, num(right), zero_y, AXIS, 1.4), line(zero_x, num(top), zero_x, num(bottom), AXIS, 1.4),
            plain(zero_x, num(top - 6), layout["expected"], "expected", anchor="middle")]

    for row in rows:
        x, y = float(row["x_residual"]), float(row["y_residual"])
        assert XLIM[0] <= x <= XLIM[1] and YLIM[0] <= y <= YLIM[1], f"match off the chart: {row['match_id']}"
        out.append(f'<circle class="m" cx="{num(px(x))}" cy="{num(py(y))}" r="{layout["dot"]}" '
                   f'fill="{DOT}" fill-opacity="0.45"/>')
    ends = [f(float(r["x_residual"]) for r in rows) for f in (min, max)]
    (x1, y1), (x2, y2) = [(px(x), py(main["b"] * x)) for x in ends]
    out.append(f'<line class="real" x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{INK}" '
               'stroke-width="2.6" stroke-linecap="round"/>')

    hint = layout["hint"]
    out += [plain(left, num(bottom + layout["hint_drop"]), hint, "← fewer than expected"),
            plain(num(right), num(bottom + layout["hint_drop"]), hint, "more than expected →", anchor="end")]
    if layout is WIDE:
        out += [plain(415, 702.54, 14, "Dribbles completed per 90, compared with expected", INK2, "middle"),
                words(30, 734.54, 12.5, MUTED, "Data: StatsBomb open data; Football-Data.co.uk for opponent strength.")]
    else:
        out += [words(48, 709.52, 13, INK2, "Dribbles completed per 90,"),
                words(48, 727.46, 13, INK2, "compared with expected"),
                words(18, 755.4, 11.5, MUTED, "Data: StatsBomb open data; Football-Data.co.uk for"),
                words(18, 771.27, 11.5, MUTED, "opponent strength.")]

    labels = ""
    by_id = {int(r["match_id"]): r for r in rows}
    for match_id, name in LABELLED.items():
        cx = round(px(float(by_id[match_id]["x_residual"])), 2)
        cy = round(py(float(by_id[match_id]["y_residual"])), 2)
        dx, dy = layout["labels"][match_id]
        labels += (f'<circle data-label-match="{match_id}" cx="{cx}" cy="{cy}" r="{layout["ring"]}" fill="none" '
                   f'stroke="{INK}" stroke-width="1.8"/><text data-label-match="{match_id}" x="{cx + dx:.2f}" '
                   f'y="{cy + dy:.2f}" font-size="{layout["label"]}" font-weight="700" fill="{INK}" '
                   f'stroke="{PAGE}" stroke-width="3" paint-order="stroke" text-anchor="end">{name}</text>')
    return "\n".join(out) + "\n" + labels + "</svg>"


def check_table(page, results):
    """The extra-checks table in the article must show the numbers in results.json."""
    checks = results["checks"]
    runs = [results["main"], checks["without_70284"], results["leave_one_season_out"]["2009/2010"],
            checks["without_adjustments"], checks["including_set_pieces"]]
    for run in runs:
        for key in ("answer_pct", "range_low_pct", "range_high_pct"):
            shown = f"{run[key]:+.2f}%".replace("-", "−")
            assert shown in page, f"article table is missing {shown}"


def chart_points(rows):
    """Add public fixture labels to the two plotted residuals, without exporting source events."""
    with (ROOT / "manifests/fixtures-appearances.csv").open(newline="", encoding="utf-8") as f:
        fixtures = {r["match_id"]: r for r in csv.DictReader(f)}
    points = []
    for row in rows:
        match = fixtures[row["match_id"]]
        assert match["season"] == row["season"] and match["home_away"] in {"home", "away"}
        points.append({
            "match_id": row["match_id"], "date": match["match_date"], "season": row["season"],
            "opponent": match["opponent"], "venue": match["home_away"],
            "completed_dribbles_per90_minus_expected": f'{float(row["x_residual"]):.6f}',
            "creation_xg_per90_minus_expected": f'{float(row["y_residual"]):.6f}',
        })
    return sorted(points, key=lambda point: point["date"])


def display(value, places):
    rounded = round(float(value), places)
    if rounded == 0:
        return f"{0:.{places}f}"
    return f"{rounded:+.{places}f}".replace("-", "−")


def data_tables(points, results):
    """Generate the two marked regions of the static chart-data page."""
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    matches, checks = [], []
    for season, count in results["sample"]["per_season"].items():
        label = season[:5] + season[-2:]
        group = [p for p in points if p["season"] == season]
        assert len(group) == count
        matches.extend([
            '<details class="season">',
            f'<summary>{label} <span>· {count} matches</span></summary>',
            '<table class="numbers">',
            f'<caption>{label} · Differences from expected per 90 minutes</caption>',
            '<thead><tr><th scope="col">Match</th><th scope="col">Dribbles</th>'
            '<th scope="col">Creation (xG)</th></tr></thead>',
            '<tbody>',
        ])
        for point in group:
            day = date.fromisoformat(point["date"])
            opponent = escape(point["opponent"])
            x = display(point["completed_dribbles_per90_minus_expected"], 2)
            y = display(point["creation_xg_per90_minus_expected"], 3)
            matches.append(
                f'<tr id="match-{int(point["match_id"])}"><th scope="row">{opponent} ({point["venue"]})'
                f'<time datetime="{day}">{day.day} {months[day.month - 1]} {day.year}</time></th><td>{x}</td><td>{y}</td></tr>'
            )
        matches.append('</tbody></table>\n</details>')

        run = results["leave_one_season_out"][season]
        cells = "".join(f'<td>{display(run[key], 2)}%</td>'
                        for key in ("answer_pct", "range_low_pct", "range_high_pct"))
        checks.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    return {"matches": "\n".join(matches), "checks": "\n".join(checks)}


def update_tables(page, tables):
    for name, rows in tables.items():
        start, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
        before, rest = page.split(start)
        _, after = rest.split(end)
        page = f"{before}{start}\n{rows}\n{end}{after}"
    return page


def main():
    results = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))
    with (ROOT / "data/analysis/residuals.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({r["match_id"] for r in rows}) == results["main"]["n_matches"]

    check_table((DOCS / "index.html").read_text(encoding="utf-8"), results)
    points = chart_points(rows)
    data_page = DOCS / "chart-data/index.html"
    page = update_tables(data_page.read_text(encoding="utf-8"), data_tables(points, results))
    for layout in (WIDE, PHONE):
        svg = draw(layout, rows, results["main"], results["settings"]["per_dribbles_per90"])
        (DOCS / layout["file"]).write_text(svg + "\n", encoding="utf-8")
    with data_page.with_name("matches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    data_page.write_text(page, encoding="utf-8")
    print("chart and tables drawn:", len(rows), "matches")


if __name__ == "__main__":
    main()
