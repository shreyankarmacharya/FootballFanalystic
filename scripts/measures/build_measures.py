"""Build the xT (pitch danger) grid, Messi's spells on the ball and the per-match measures.

Run:  .venv/bin/python scripts/measures/build_measures.py

A spell starts when Messi gets the ball and ends when he passes, shoots, loses it or play stops.
A spell is "dribble-led" if he completed a dribble in it. Events are read one match at a time.
Outputs: data/measures/xt_grid.csv, messi_spells.csv, messi_match_measures.csv, build_stats.csv
"""
from __future__ import annotations

import csv
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import (CELL, DRIBBLE_COMPLETE, DUEL_WON, FIFTY_WON, GRID_X, GRID_Y, INTERCEPTION_WON, MEASURES,
                    PASS_INJURY_CLEARANCE, PASS_LOST_OUTCOMES, PENALTY_SHOT_TYPE, PROCESSED, SET_PIECE_PASS_TYPES,
                    STOPPAGE_TYPES, TEAM_ID, VIEWS, CORNER, FREE_KICK, DIRECT_SET_PIECE_SHOT_TYPES, cell_of,
                    foul_advantage, in_intervals, is_messi, is_on_ball, kind, load_events, load_intervals,
                    load_overrides, read_csv, sub_id)

UNKNOWN_ENDS = {"teammate_touch", "stoppage"}
NCELL = GRID_X * GRID_Y


# --------------------------------------------------------------------------------------------- xT
class XTCounts:
    def __init__(self):
        self.shots = np.zeros(NCELL)
        self.xg_sum = np.zeros(NCELL)
        self.moves = np.zeros(NCELL)
        self.trans = np.zeros((NCELL, NCELL))
        self.clamped = 0
        self.skipped_no_location = 0
        self.n_actions = Counter()

    def add_match(self, events):
        for e in events:
            if e.get("player", {}).get("id") == 5503:
                continue  # Messi's own actions are left out of the danger map
            t = kind(e)
            if t == "Shot":
                st = sub_id(e, "shot", "type")
                if st == PENALTY_SHOT_TYPE:
                    continue
                if st in DIRECT_SET_PIECE_SHOT_TYPES:
                    self.n_actions["excluded_direct_" + DIRECT_SET_PIECE_SHOT_TYPES[st].lower().replace(" ", "_")
                                   + "_shot"] += 1
                    continue
                if "location" not in e:
                    self.skipped_no_location += 1
                    continue
                c, cl = cell_of(e["location"])
                self.clamped += cl
                self.shots[c] += 1
                self.xg_sum[c] += float(e["shot"]["statsbomb_xg"])
                self.n_actions["shot"] += 1
            elif t in ("Pass", "Carry"):
                if t == "Pass" and sub_id(e, "pass", "type") in SET_PIECE_PASS_TYPES:
                    continue
                key = "pass" if t == "Pass" else "carry"
                end = (e.get(key) or {}).get("end_location")
                if "location" not in e or end is None:
                    self.skipped_no_location += 1
                    continue
                c, cl = cell_of(e["location"])
                self.clamped += cl
                self.moves[c] += 1
                success = t == "Carry" or sub_id(e, "pass", "outcome") is None
                if success:
                    c2, cl2 = cell_of(end)
                    self.clamped += cl2
                    self.trans[c, c2] += 1
                self.n_actions[key + ("_success" if success else "_fail")] += 1

    def solve(self, tol=1e-6, max_iter=10000):
        total = self.shots + self.moves
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(total > 0, self.shots / total, 0.0)
            m = np.where(total > 0, self.moves / total, 0.0)
            g = np.where(self.shots > 0, self.xg_sum / self.shots, 0.0)
            T = np.where(self.moves[:, None] > 0, self.trans / self.moves[:, None], 0.0)
        xt = np.zeros(NCELL)
        it = 0
        while True:
            it += 1
            new = s * g + m * (T @ xt)
            delta = np.max(np.abs(new - xt))
            xt = new
            if delta < tol or it >= max_iter:
                break
        if (m <= 0).any():
            bad = [int(c) for c in np.where(m <= 0)[0]]
            raise SystemExit(f"STOP: grid cells with m = 0: {bad}")
        baseline = (xt - s * g) / m  # value of an average non-shooting action from the cell
        return dict(s=s, m=m, g=g, T=T, xt=xt, baseline=baseline, iterations=it, last_delta=delta, total=total)


# ------------------------------------------------------------------------------------------ spells
def won_duel(e):
    t = kind(e)
    if t == "Duel":
        return sub_id(e, "duel", "outcome") in DUEL_WON
    if t == "50/50":
        return sub_id(e, "50_50", "outcome") in FIFTY_WON
    return False


def listed_start(e, events, pos):
    """Start rule for an eligible Messi event when no spell is open. Returns a label or None."""
    t = kind(e)
    if t == "Pass" and sub_id(e, "pass", "type") in SET_PIECE_PASS_TYPES:
        return "set_piece_" + SET_PIECE_PASS_TYPES[sub_id(e, "pass", "type")].lower().replace(" ", "_").replace("-", "_")
    if t == "Ball Receipt*" and sub_id(e, "ball_receipt", "outcome") is None:
        return "ball_receipt"
    if t == "Ball Recovery" and not (e.get("ball_recovery") or {}).get("recovery_failure"):
        return "ball_recovery"
    if t == "Interception" and sub_id(e, "interception", "outcome") in INTERCEPTION_WON:
        return "interception"
    if t in ("Duel", "50/50") and won_duel(e):
        for nxt in events[pos + 1:]:
            if is_messi(nxt):
                if kind(nxt) in ("Carry", "Dribble", "Pass", "Shot"):
                    return "duel_won" if t == "Duel" else "fifty_fifty_won"
                return None
    return None


IMPLICIT_START_TYPES = {"Pass", "Shot", "Carry", "Dribble", "Foul Won"}


def loc(e, key=None):
    if key:
        v = (e.get(key) or {}).get("end_location")
    else:
        v = e.get("location")
    return (float(v[0]), float(v[1])) if v is not None else (None, None)


class Spell:
    def __init__(self, mid, e, start_type, start_rule):
        self.match_id = mid
        self.start = e
        self.start_type = start_type
        self.start_rule = start_rule
        self.messi_events = []
        self.end = None
        self.end_type = None
        self.end_detail = ""
        self.advantage_fouls = []  # Messi Foul Won events played with advantage inside this spell

    def add(self, e):
        self.messi_events.append(e)

    def close(self, e, end_type, detail=""):
        self.end, self.end_type, self.end_detail = e, end_type, detail


def end_for_messi_pass(e):
    o = sub_id(e, "pass", "outcome")
    if o is None:
        return "pass_complete", ""
    if o in PASS_LOST_OUTCOMES:
        return "pass_lost", PASS_LOST_OUTCOMES[o]
    if o == PASS_INJURY_CLEARANCE:
        return "stoppage", "messi_pass_injury_clearance"
    return "stoppage", f"messi_pass_outcome_{o}"


def build_spells(mid, events, intervals, cutoff, stats):
    by_id = {e["id"]: e for e in events}
    spells = []
    sp = None
    period = None
    for pos, e in enumerate(events):
        t = kind(e)
        if e["period"] != period:
            if sp is not None:
                sp.close(e, "stoppage", "period_change_without_half_end")
                spells.append(sp)
                sp = None
            period = e["period"]
        messi = is_messi(e)
        if sp is None:
            if not messi or not in_intervals(e, intervals, cutoff):
                continue
            label = listed_start(e, events, pos)
            if label is None:
                if t in IMPLICIT_START_TYPES:
                    label, rule = "implicit_" + t.lower().replace(" ", "_"), "implicit"
                    stats["implicit_start_" + t] += 1
                    if t == "Foul Won" and foul_advantage(e, by_id):
                        stats["implicit_start_Foul Won_with_advantage"] += 1
                else:
                    if is_on_ball(e):
                        stats["messi_onball_no_spell_" + t] += 1
                    continue
            else:
                rule = "listed"
            sp = Spell(mid, e, label, rule)
            if label.startswith("set_piece_"):
                sp.add(e)
                end_type, detail = end_for_messi_pass(e)
                sp.close(e, end_type, detail)
                spells.append(sp)
                sp = None
                continue
            if rule == "listed":
                sp.add(e)
                continue
            # implicit start: fall through so the event itself is processed inside the spell
        # ---- spell open
        if t in STOPPAGE_TYPES:
            sp.close(e, "stoppage", t)
        elif messi:
            if t == "Pass":
                if sub_id(e, "pass", "type") in SET_PIECE_PASS_TYPES and sp.start is not e:
                    # The ball went dead with no Messi pass and he takes the restart (a stoppage);
                    # the open spell ends on the event before the restart, which starts its own spell.
                    stats["messi_restart_while_spell_open"] += 1
                    sp.close(events[pos - 1], "stoppage", "messi_restart_follows")
                    spells.append(sp)
                    sp = Spell(mid, e, listed_start(e, events, pos), "listed")
                sp.add(e)
                sp.close(e, *end_for_messi_pass(e))
            elif t == "Shot":
                sp.add(e)
                sp.close(e, "own_shot")
            elif t == "Foul Won":
                sp.add(e)
                if (e.get("foul_won") or {}).get("penalty"):
                    sp.close(e, "penalty_won")
                elif foul_advantage(e, by_id):
                    # Play went on, so the spell continues; the foul stays in the spell's events.
                    sp.advantage_fouls.append(e)
                    stats["advantage_foul_won_spell_continues"] += 1
                else:
                    sp.close(e, "foul_won")
            else:
                if not in_intervals(e, intervals, cutoff):
                    stats["messi_event_outside_interval_in_open_spell"] += 1
                sp.add(e)
        elif e.get("team", {}).get("id") == TEAM_ID:
            if is_on_ball(e):
                if t == "Pass" and sub_id(e, "pass", "type") in SET_PIECE_PASS_TYPES:
                    sp.close(e, "stoppage", "teammate_restart_" + SET_PIECE_PASS_TYPES[sub_id(e, "pass", "type")])
                else:
                    sp.close(e, "teammate_touch", t)
        else:  # opponent
            if is_on_ball(e):
                if t in ("Duel", "Block", "50/50") and not won_duel(e):
                    stats["opponent_" + t + "_not_breaking"] += 1  # decided by the next on-ball event
                else:
                    sp.close(e, "lost_other", "opponent_" + t)
        if sp is not None and sp.end is not None:
            spells.append(sp)
            sp = None
    if sp is not None:
        sp.close(events[-1], "stoppage", "end_of_events")
        spells.append(sp)
    return spells


# ------------------------------------------------------------------------------------------ main
def main():
    MEASURES.mkdir(parents=True, exist_ok=True)
    print("writing to", MEASURES)
    overrides = load_overrides()
    intervals = load_intervals(overrides)
    cutoffs = {mid: int(r["cutoff_event_index"]) for mid, r in overrides.items()}
    matches = read_csv(PROCESSED / "matches.csv")
    appear_ids = [int(r["match_id"]) for r in matches]
    import os
    from common import EVENTS_DIR
    all_ids = sorted(int(p.split(".")[0]) for p in os.listdir(EVENTS_DIR) if p.endswith(".json"))
    assert len(all_ids) == 524, len(all_ids)

    links = defaultdict(dict)  # pass_id -> record
    for r in read_csv(PROCESSED / "shot_assisting_passes.csv"):
        links[r["pass_id"]] = r

    xtc = XTCounts()
    stats = Counter()
    raw_spells = []
    appear = set(appear_ids)
    for k, mid in enumerate(all_ids):
        events = load_events(mid)
        xtc.add_match(events)
        if mid in appear:
            sp = build_spells(mid, events, intervals.get(mid, []), cutoffs.get(mid), stats)
            for s in sp:
                raw_spells.append(summarise(s))
        del events
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/524 matches", flush=True)

    res = xtc.solve()
    xt = res["xt"]
    base = res["baseline"]
    write_grid(res)

    def xt_at(x, y):
        if x is None:
            return None
        return float(xt[cell_of((x, y))[0]])

    def base_at(x, y):
        if x is None:
            return None
        return float(base[cell_of((x, y))[0]])

    # values and labels
    for i, s in enumerate(raw_spells):
        s["spell_id"] = f"{s['match_id']}-{i:06d}"
        s["start_xt"] = xt_at(s["start_x"], s["start_y"])  # stored for reference only
        s["start_baseline"] = base_at(s["start_x"], s["start_y"])
        et = s["end_type"]
        if et == "pass_complete":
            s["end_danger"] = xt_at(s["end_x"], s["end_y"])
        elif et in ("foul_won", "penalty_won"):
            s["end_danger"] = xt_at(s["end_x"], s["end_y"])
        elif et in ("pass_lost", "lost_other"):
            s["end_danger"] = 0.0
        else:
            s["end_danger"] = None  # own_shot (other family) and unknown ends
        s["spell_value"] = (s["end_danger"] - s["start_baseline"]) if (s["end_danger"] is not None and et != "own_shot") else None
        s["unknown_end"] = et in UNKNOWN_ENDS
        s["eligible_A"] = True
        s["eligible_B"] = not (s["start_play_pattern_id"] in (2, 3) or s["start_pass_type_id"] in (CORNER, FREE_KICK))
        lk = links.get(s["end_event_id"]) if s["end_event_type"] == "Pass" and s["end_is_messi"] else None
        s["linked_shot_id"] = lk["shot_id"] if lk else ""
        for v, name in VIEWS.items():
            s[f"creates_chance_{v}"] = bool(lk and s["end_has_assist_flag"] and lk[f"{name}_eligible"] == "True")
    cols = ["spell_id", "match_id", "period", "start_event_id", "start_index", "start_timestamp", "start_type",
            "start_rule", "start_play_pattern_id", "start_pass_type_id", "start_x", "start_y", "start_xt", "start_baseline",
            "end_event_id", "end_index", "end_timestamp", "end_event_type", "end_is_messi", "end_type", "end_detail",
            "end_x", "end_y", "end_danger", "spell_value", "unknown_end", "dribble_led", "n_complete_dribbles",
            "n_incomplete_dribbles", "n_carries", "n_advantage_fouls", "advantage_foul_ids", "n_messi_events",
            "messi_event_ids", "eligible_A", "eligible_B",
            "end_has_assist_flag", "linked_shot_id", "creates_chance_A", "creates_chance_B", "own_shot_id"]
    # Stop if unknown ends are above 5 % in either view
    unknown_share = {}
    for v in VIEWS:
        el = [s for s in raw_spells if s[f"eligible_{v}"]]
        unknown_share[v] = sum(1 for s in el if s["unknown_end"]) / len(el)
        stats[f"unknown_end_share_{v}_per_million"] = round(unknown_share[v] * 1e6)
    with open(MEASURES / "messi_spells.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in raw_spells:
            w.writerow({c: fmt(s.get(c)) for c in cols})
    print("spells:", len(raw_spells))
    print("stats:", dict(stats))
    with open(MEASURES / "build_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["stat", "count"])
        for k_, v_ in sorted(stats.items()):
            w.writerow([k_, v_])
        w.writerow(["xt_iterations", res["iterations"]])
        w.writerow(["xt_last_delta", repr(float(res["last_delta"]))])
        w.writerow(["xt_clamped_locations", xtc.clamped])
        w.writerow(["xt_skipped_no_location", xtc.skipped_no_location])
        for k_, v_ in sorted(xtc.n_actions.items()):
            w.writerow(["xt_training_" + k_, v_])

    if any(sh > 0.05 for sh in unknown_share.values()):
        raise SystemExit(f"STOP: unknown ends exceed 5 %: {unknown_share}")
    build_match_table(matches, raw_spells, cutoffs, overrides)


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return v


def summarise(sp):
    s, e = sp.start, sp.end
    end_messi = is_messi(e)
    if sp.end_type == "pass_complete":
        ex, ey = loc(e, "pass")
    elif sp.end_type in ("foul_won", "penalty_won"):
        ex, ey = loc(e)
    else:
        ex, ey = None, None
    sx, sy = loc(s)
    end_idx = e["index"]
    dribbles = [m for m in sp.messi_events if kind(m) == "Dribble" and m["index"] < end_idx]
    comp = sum(1 for m in dribbles if sub_id(m, "dribble", "outcome") == DRIBBLE_COMPLETE)
    pas = (e.get("pass") or {}) if kind(e) == "Pass" else {}
    return {
        "match_id": sp.match_id, "period": s["period"], "start_event_id": s["id"], "start_index": s["index"],
        "start_timestamp": s["timestamp"], "start_type": sp.start_type, "start_rule": sp.start_rule,
        "start_play_pattern_id": s.get("play_pattern", {}).get("id"),
        "start_pass_type_id": sub_id(s, "pass", "type") if kind(s) == "Pass" else "",
        "start_x": sx, "start_y": sy,
        "end_event_id": e["id"], "end_index": end_idx, "end_timestamp": e["timestamp"], "end_event_type": kind(e),
        "end_is_messi": end_messi, "end_type": sp.end_type, "end_detail": sp.end_detail, "end_x": ex, "end_y": ey,
        "dribble_led": comp > 0, "n_complete_dribbles": comp, "n_incomplete_dribbles": len(dribbles) - comp,
        "n_carries": sum(1 for m in sp.messi_events if kind(m) == "Carry"),
        "n_advantage_fouls": len(sp.advantage_fouls), "advantage_foul_ids": ";".join(f["id"] for f in sp.advantage_fouls),
        "n_messi_events": len(sp.messi_events),
        "messi_event_ids": ";".join(m["id"] for m in sp.messi_events),
        "end_has_assist_flag": bool(pas.get("shot_assist") or pas.get("goal_assist")) if end_messi else False,
        "own_shot_id": e["id"] if sp.end_type == "own_shot" else "",
    }


def write_grid(res):
    with open(MEASURES / "xt_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "cx", "cy", "x_min", "x_max", "y_min", "y_max", "n_actions", "n_shots", "n_moves",
                    "s", "m", "g", "xT", "baseline"])
        for c in range(NCELL):
            cx, cy = divmod(c, GRID_Y)
            n_sh = int(round(res["s"][c] * res["total"][c]))
            w.writerow([c, cx, cy, cx * CELL, (cx + 1) * CELL, cy * CELL, (cy + 1) * CELL, int(res["total"][c]),
                        n_sh, int(res["total"][c]) - n_sh, repr(float(res["s"][c])), repr(float(res["m"][c])),
                        repr(float(res["g"][c])), repr(float(res["xt"][c])), repr(float(res["baseline"][c]))])


# ------------------------------------------------------------------------------------- match table
MEASURE_CODES = ["T1", "T2", "T3", "T4", "T5", "T5n", "H1", "H2", "H3", "P1"]


def build_match_table(matches, spells, cutoffs, overrides):
    by_end = {}
    for s in spells:
        by_end.setdefault((s["match_id"], s["end_event_id"]), []).append(s)
    links = read_csv(PROCESSED / "shot_assisting_passes.csv")
    shots = [r for r in read_csv(PROCESSED / "barcelona_shots.csv") if r["is_messi_own_shot"] == "True"]
    spells_by_match = defaultdict(list)
    for s in spells:
        spells_by_match[s["match_id"]].append(s)

    def before_cutoff(mid, idx):
        c = cutoffs.get(mid)
        return c is None or int(idx) < c

    rows = []
    for m in matches:
        mid = int(m["match_id"])
        row = {k: m[k] for k in ("match_id", "season", "match_date", "opponent", "home_away")}
        ov = overrides.get(mid)
        row["messi_elapsed_seconds"] = ov["override_messi_elapsed_seconds"] if ov else m["messi_elapsed_seconds"]
        row["exposure_source"] = "override" if ov else "prepared"
        for v, name in VIEWS.items():
            acc = {c: {"dribble_led": 0.0, "other": 0.0} for c in MEASURE_CODES}
            # Family T, counts from prepared links
            for lk in links:
                if int(lk["match_id"]) != mid or lk[f"{name}_eligible"] != "True":
                    continue
                if not (before_cutoff(mid, lk["pass_index"]) and before_cutoff(mid, lk["shot_index"])):
                    continue
                home = by_end.get((mid, lk["pass_id"]), [])
                if len(home) != 1:
                    raise SystemExit(f"chance pass {lk['pass_id']} sits in {len(home)} spells")
                part = "dribble_led" if home[0]["dribble_led"] else "other"
                xg = float(lk["xg"])
                acc["T1"][part] += 1
                acc["T2"][part] += xg
                acc["T3"][part] += 1 if xg >= 0.20 else 0
                acc["T4"][part] += 1 if lk["shot_goal"] == "True" else 0
            # T5 / P1 from spells
            for s in spells_by_match[mid]:
                part = "dribble_led" if s["dribble_led"] else "other"
                if s["end_type"] == "penalty_won":
                    acc["P1"][part] += 1
                if not s[f"eligible_{v}"] or s["end_type"] == "own_shot" or s["unknown_end"]:
                    continue
                acc["T5"][part] += s["spell_value"]
                acc["T5n"][part] += 1
            # Family H
            for sh in shots:
                if int(sh["match_id"]) != mid or sh[f"{name}_eligible"] != "True" or not before_cutoff(mid, sh["event_index"]):
                    continue
                home = [s for s in by_end.get((mid, sh["event_id"]), []) if s["end_type"] == "own_shot"]
                if len(home) != 1:
                    raise SystemExit(f"shot {sh['event_id']} sits in {len(home)} own_shot spells")
                part = "dribble_led" if home[0]["dribble_led"] else "other"
                xg = float(sh["xg"])
                acc["H1"][part] += 1
                acc["H2"][part] += xg
                acc["H3"][part] += 1 if sh["shot_outcome"] == "Goal" else 0
            for c in MEASURE_CODES:
                d, o = acc[c]["dribble_led"], acc[c]["other"]
                is_count = c not in ("T2", "T5", "H2")
                row[f"{v}_{c}_total"] = int(d + o) if is_count else d + o
                row[f"{v}_{c}_dribble_led"] = int(d) if is_count else d
                row[f"{v}_{c}_other"] = int(o) if is_count else o
            ms = [s for s in spells_by_match[mid] if s[f"eligible_{v}"]]
            row[f"{v}_spells_all"] = len(ms)
            row[f"{v}_spells_unknown_end"] = sum(1 for s in ms if s["unknown_end"])
            row[f"{v}_spells_own_shot"] = sum(1 for s in ms if s["end_type"] == "own_shot")
        rows.append(row)
    cols = list(rows[0].keys())
    with open(MEASURES / "messi_match_measures.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r[c]) for c in cols})
    print("match rows:", len(rows))


if __name__ == "__main__":
    main()
