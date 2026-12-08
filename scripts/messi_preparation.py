"""Small, standard-library-only timing/link/filter primitives for preparation.

All times are integer milliseconds internally; CSV exposures use seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from decimal import Decimal
import json
import math

from download_statsbomb import MESSI_ID, TEAM_ID

VIEWS = ("all_nonpenalty", "nonpenalty_excl_corner_freekick")
OFFSETS = {1: 0, 2: 2700, 3: 5400, 4: 6300}
SHOT_TYPES = {61: "Corner", 62: "Free Kick", 87: "Open Play", 88: "Penalty"}
PATTERNS = {1: "Regular Play", 2: "From Corner", 3: "From Free Kick", 4: "From Throw In",
            5: "Other", 6: "From Counter", 7: "From Goal Kick", 8: "From Keeper", 9: "From Kick Off"}
DRIBBLE_OUTCOMES = {8: "Complete", 9: "Incomplete"}
NON_ACTIONS = {"Bad Behaviour", "Injury Stoppage", "Substitution", "Player On", "Player Off"}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def clock_ms(value):
    """Accept HH:MM:SS.sss event clocks and MM:SS lineup clocks exactly."""
    parts = str(value).split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid clock: {value!r}")
    seconds = Decimal(parts[-1])
    minutes = int(parts[-2])
    hours = int(parts[0]) if len(parts) == 3 else 0
    if not 0 <= seconds < 60 or minutes < 0 or hours < 0 or (len(parts) == 3 and minutes >= 60):
        raise ValueError(f"Invalid clock: {value!r}")
    milliseconds = (hours * 3600 + minutes * 60 + seconds) * 1000
    if milliseconds != milliseconds.to_integral_value():
        raise ValueError("Clock precision finer than a millisecond; preserve for review")
    return int(milliseconds)


def event_ms(event):
    return clock_ms(event["timestamp"])


def identity(event, field):
    return event.get(field, {}).get("id")


def kind(event):
    return event.get("type", {}).get("name")


def is_messi(event):
    return identity(event, "player") == MESSI_ID and identity(event, "team") == TEAM_ID


def card(event):
    return event.get("foul_committed", {}).get("card") or event.get("bad_behaviour", {}).get("card") or {}


def dismissal(event):
    return card(event).get("id") in (5, 6) or card(event).get("name") in ("Red Card", "Second Yellow")


class Issues:
    def __init__(self):
        self.rows = []

    def add(self, match_id, code, detail, event_id=None, severity="warning"):
        self.rows.append({"match_id": match_id, "event_id": event_id, "severity": severity,
                          "code": code, "detail_json": compact(detail)})


@dataclass
class Interval:
    period: int
    start_ms: int | None
    end_ms: int | None
    start_index: int | None
    end_index_exclusive: int | None
    start_event_id: str | None
    end_event_id: str | None
    position_rows: list[int]
    status: str = "reconciled"
    coarse_start_ms: int | None = None
    coarse_end_ms: int | None = None

    def row(self):
        row = asdict(self)
        row["start_seconds"] = None if self.start_ms is None else self.start_ms / 1000
        row["end_seconds"] = None if self.end_ms is None else self.end_ms / 1000
        row["elapsed_seconds"] = (self.end_ms - self.start_ms) / 1000 if self.status == "reconciled" else None
        row["position_rows_json"] = compact(row.pop("position_rows"))
        return row


def period_bounds(events, match_id, issues):
    bounds = {}
    for period in sorted({e["period"] for e in events}):
        own = [e for e in events if e["period"] == period]
        starts = [e for e in own if kind(e) == "Half Start"]
        ends = [e for e in own if kind(e) == "Half End"]
        # The feed contains one annotation for each team. They must agree.
        valid = bool(starts and ends and len({event_ms(e) for e in starts}) == 1
                     and len({event_ms(e) for e in ends}) == 1)
        if not valid:
            issues.add(match_id, "period_boundary_unresolved", {"period": period, "starts": starts, "ends": ends}, severity="unresolved")
        start = min(starts, key=lambda e: e["index"]) if starts else None
        end = max(ends, key=lambda e: e["index"]) if ends else None
        bounds[period] = {"start": start, "end": end, "starts": starts, "ends": ends,
                          "start_ms": event_ms(start) if start and valid else None,
                          "end_ms": event_ms(end) if end and valid else None, "valid": valid}
        if valid and (event_ms(start) != 0 or event_ms(end) <= event_ms(start)):
            bounds[period]["valid"] = False
            issues.add(match_id, "period_duration_unresolved", {"period": period}, severity="unresolved")
    return bounds


def transitions(events):
    entries, exits = [], []
    for event in events:
        if identity(event, "team") != TEAM_ID:
            continue
        if kind(event) == "Substitution" and event.get("substitution", {}).get("replacement", {}).get("id") == MESSI_ID:
            entries.append(event)
        if is_messi(event):
            if kind(event) == "Player On":
                entries.append(event)
            if kind(event) in ("Substitution", "Player Off") or dismissal(event):
                exits.append(event)
    return entries, exits


def reconcile_intervals(positions, events, bounds, match_id, issues):
    """Union positions per period BEFORE refining physical entry/exit boundaries.

    Tactical shifts are role changes. Touching/overlapping role intervals are
    merged. Only exact same-second, same-period physical transitions refine the
    supplied second-resolution clock. Unmatched boundaries remain unresolved.
    """
    pieces = {}
    zero_positions = []
    last_period = max(bounds)
    for number, pos in enumerate(positions, 1):
        try:
            fp = pos["from_period"]
            tp = pos["to_period"] if pos["to"] is not None else last_period
            start = clock_ms(pos["from"]) - OFFSETS[fp] * 1000
            end = clock_ms(pos["to"]) - OFFSETS[tp] * 1000 if pos["to"] is not None else bounds[tp]["end_ms"]
            if fp > tp or start < 0 or (pos["to"] is None and pos["end_reason"] != "Final Whistle"):
                raise ValueError("Invalid position endpoints/reason")
            if fp == tp and start == end:
                zero_positions.append(number)
            for period in range(fp, tp + 1):
                b = bounds[period]
                a = start if period == fp else b["start_ms"]
                z = end if period == tp else b["end_ms"]
                if a is None or z is None or not b["valid"] or a > z or a < 0:
                    raise ValueError("Missing/reversed period endpoints")
                # A second-resolution end can be up to .999s before its event.
                if a > b["end_ms"] or z > b["end_ms"]:
                    raise ValueError("Position extends past period end")
                if a != z:
                    pieces.setdefault(period, []).append((a, z, [number]))
        except (ValueError, KeyError, TypeError) as exc:
            issues.add(match_id, "position_interval_unresolved", {"position_row": number, "raw": pos, "reason": str(exc)}, severity="unresolved")
    if zero_positions:
        issues.add(match_id, "zero_duration_position_records", {"position_rows": zero_positions}, severity="info")
    entries, exits = transitions(events)
    intervals = []
    used_entries, used_exits = set(), set()
    for period, parts in sorted(pieces.items()):
        merged = []
        for a, z, numbers in sorted(parts):
            if merged and a <= merged[-1][1]:
                previous = merged[-1]
                if a < previous[1]:
                    issues.add(match_id, "overlapping_positions_merged", {"period": period, "position_rows": previous[2] + numbers}, severity="info")
                merged[-1] = (previous[0], max(previous[1], z), previous[2] + numbers)
            else:
                merged.append((a, z, numbers))
        for a, z, numbers in merged:
            b = bounds[period]
            candidates_on = [e for e in entries if e["period"] == period and event_ms(e) // 1000 == a // 1000]
            candidates_off = [e for e in exits if e["period"] == period and event_ms(e) // 1000 == z // 1000]
            on = candidates_on[0] if len(candidates_on) == 1 else None
            off = candidates_off[0] if len(candidates_off) == 1 else None
            if on:
                start_ms, start_index, start_id = event_ms(on), on["index"] + 1, on["id"]
                used_entries.add(on["id"])
            elif a == b["start_ms"] and not candidates_on:
                start_ms, start_index, start_id = a, b["start"]["index"], b["start"]["id"]
            else:
                start_ms, start_index, start_id = None, None, None
            if off:
                end_ms, end_index, end_id = event_ms(off), off["index"], off["id"]
                used_exits.add(off["id"])
            elif z == b["end_ms"] and not candidates_off:
                end_ms, end_index, end_id = z, b["end"]["index"] + 1, b["end"]["id"]
            else:
                end_ms, end_index, end_id = None, None, None
            status = "reconciled"
            if None in (start_ms, end_ms, start_index, end_index) or end_ms < start_ms or end_index < start_index:
                status = "unresolved"
                issues.add(match_id, "participation_boundary_unresolved", {"period": period, "coarse_start_ms": a, "coarse_end_ms": z,
                           "position_rows": numbers, "entry_candidates": [e["id"] for e in candidates_on],
                           "exit_candidates": [e["id"] for e in candidates_off]}, severity="unresolved")
            intervals.append(Interval(period, start_ms, end_ms, start_index, end_index, start_id, end_id, sorted(set(numbers)), status, a, z))
    # Half-time substitutions can sit on the empty side of a period boundary.
    # There is no elapsed exposure there, but the transition must still agree.
    for e, used, label in [(e, used_entries, "entry") for e in entries] + [(e, used_exits, "exit") for e in exits]:
        if e["id"] in used:
            continue
        boundary_zero = event_ms(e) == 0 and any(
            p.get("from_period" if label == "entry" else "to_period") == e["period"]
            and p.get("from" if label == "entry" else "to") is not None
            and clock_ms(p["from" if label == "entry" else "to"]) == OFFSETS[e["period"]] * 1000 for p in positions)
        if boundary_zero:
            issues.add(match_id, "halftime_transition_zero_exposure", {"transition": label}, e["id"], "info")
        else:
            issues.add(match_id, "unreconciled_participation_transition", {"transition": label, "period": e["period"], "timestamp": e["timestamp"]}, e["id"], "unresolved")
    # A starting player must have exposure in period 1; an incoming player may
    # have a harmless zero-duration tactical position record at the same clock.
    starts = any(kind(e) == "Starting XI" and identity(e, "team") == TEAM_ID and any(
        p.get("player", {}).get("id") == MESSI_ID for p in e.get("tactics", {}).get("lineup", [])) for e in events)
    if starts and not any(i.period == 1 and i.start_ms == 0 for i in intervals):
        issues.add(match_id, "starting_xi_interval_disagreement", {}, severity="unresolved")
    for off in exits:
        if not (kind(off) == "Player Off" and off.get("player_off", {}).get("permanent")):
            continue
        later = [e for e in events if e["index"] > off["index"] and identity(e, "team") == TEAM_ID and kind(e) == "Tactical Shift"
                 and any(p.get("player", {}).get("id") == MESSI_ID for p in e.get("tactics", {}).get("lineup", []))]
        if later:
            issues.add(match_id, "permanent_exit_tactical_lineup_conflict", {"permanent_off_event_id": off["id"],
                       "permanent_off_timestamp": off["timestamp"], "permanent_off_period": off["period"],
                       "later_tactical_event_ids": [e["id"] for e in later],
                       "later_tactical_timestamps": [e["timestamp"] for e in later]}, off["id"], "unresolved")
    return intervals


def exposure(event, intervals, appearance, timing_resolved=True):
    """Index is the source's within-period order; clocks are an independent audit.

    Incoming transition itself is excluded; exit and later events are excluded.
    Same-time actions are assigned by index. Administrative off/on records can
    legitimately sit outside active intervals. No clock is altered or resorted.
    """
    if not appearance:
        return False, False
    known = [i for i in intervals if i.period == event["period"] and i.status == "reconciled"]
    by_order = any(i.start_index <= event["index"] < i.end_index_exclusive for i in known)
    by_clock = any(i.start_ms <= event_ms(event) <= i.end_ms for i in known)
    # A later disputed interval does not invalidate a verified earlier spell.
    # Outside the verified spells, unresolved reconciliation remains unknown.
    if by_order:
        return True, by_clock
    if not timing_resolved or any(i.status != "reconciled" for i in intervals):
        return None, by_clock
    return by_order, by_clock


def numeric_xg(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def shot_filter(event):
    """Two views: all non-penalty shots, and those outside corner and free-kick moves."""
    typ = event.get("shot", {}).get("type", {})
    pattern = event.get("play_pattern", {})
    type_known = SHOT_TYPES.get(typ.get("id")) == typ.get("name") and bool(typ)
    pattern_known = PATTERNS.get(pattern.get("id")) == pattern.get("name") and bool(pattern)
    penalty = typ.get("id") == 88 or typ.get("name") == "Penalty"
    phase_reasons = []
    if typ.get("id") in (61, 62) or typ.get("name") in ("Corner", "Free Kick"):
        phase_reasons.append("direct_corner_or_free_kick")
    if pattern.get("id") in (2, 3) or pattern.get("name") in ("From Corner", "From Free Kick"):
        phase_reasons.append("corner_or_free_kick_phase")
    a = False if penalty else True if type_known else None
    b = False if penalty or phase_reasons else True if type_known and pattern_known else None
    return {VIEWS[0]: (a, "penalty" if penalty else "" if a else "shot_type_unknown_or_inconsistent"),
            VIEWS[1]: (b, ";".join((["penalty"] if penalty else []) + phase_reasons) if b is False
                       else "" if b else "shot_type_or_phase_unknown_or_inconsistent")}


def both(*values):
    return False if False in values else None if None in values else True


def build_links(events, match_id, issues):
    """Audit explicit links for ALL players; return Messi pass candidate records.

    One consistent direction suffices. Conflicting or multiply attributed links
    stay unresolved. Assist flags establish a candidate, never a guessed target.
    """
    by_id = {e["id"]: e for e in events}
    forwards, reverses, candidates = {}, {}, set()
    for e in events:
        if kind(e) == "Pass":
            p = e.get("pass", {})
            if p.get("assisted_shot_id"):
                forwards[e["id"]] = p["assisted_shot_id"]
                candidates.add(e["id"])
            if p.get("shot_assist") or p.get("goal_assist"):
                candidates.add(e["id"])
        if kind(e) == "Shot" and e.get("shot", {}).get("key_pass_id"):
            pid = e["shot"]["key_pass_id"]
            reverses.setdefault(pid, []).append(e["id"])
            candidates.add(pid)
    shot_sources = {}
    for pid, sid in forwards.items():
        shot_sources.setdefault(sid, set()).add(pid)
    for pid, sids in reverses.items():
        for sid in sids:
            shot_sources.setdefault(sid, set()).add(pid)
    audit, messi = [], []
    for pid in sorted(candidates, key=lambda x: (by_id.get(x, {}).get("index", 10**9), x)):
        p = by_id.get(pid)
        target_ids = sorted(set(([forwards[pid]] if pid in forwards else []) + reverses.get(pid, [])))
        problems = []
        if p is None or kind(p) != "Pass":
            problems.append("key_pass_target_missing_or_not_pass")
        if len(target_ids) != 1:
            problems.append("missing_shot_link" if not target_ids else "conflicting_shot_links")
        s = by_id.get(target_ids[0]) if len(target_ids) == 1 else None
        if target_ids and (s is None or kind(s) != "Shot"):
            problems.append("assisted_target_missing_or_not_shot")
        if p is not None and s is not None:
            if identity(p, "team") != identity(s, "team"):
                problems.append("pass_shot_team_mismatch")
            if identity(s, "player") is None or identity(p, "player") is None or identity(p, "player") == identity(s, "player"):
                problems.append("pass_shooter_not_distinct_teammates")
            if p["period"] != s["period"] or p["index"] >= s["index"]:
                problems.append("pass_shot_order_or_period_mismatch")
            if len(shot_sources.get(s["id"], ())) != 1:
                problems.append("shot_multiple_pass_attribution")
            reciprocal = s.get("shot", {}).get("key_pass_id")
            if reciprocal and reciprocal != pid:
                problems.append("reciprocal_link_conflict")
        for problem in problems:
            issues.add(match_id, problem, {"pass_id": pid, "target_ids": target_ids}, pid, "unresolved")
        mode = "reciprocal" if pid in forwards and reverses.get(pid) else "pass_assisted_shot_id" if pid in forwards else "shot_key_pass_id" if reverses.get(pid) else "flags_only"
        if p and s and not problems:
            payload = p.get("pass", {})
            goal = s.get("shot", {}).get("outcome", {}).get("name") == "Goal"
            if not (payload.get("shot_assist") or payload.get("goal_assist")):
                issues.add(match_id, "linked_pass_without_assist_flag", {"shot_id": s["id"]}, pid)
            if payload.get("shot_assist") and payload.get("goal_assist"):
                issues.add(match_id, "both_assist_flags_single_pass", {"shot_id": s["id"]}, pid)
            if bool(payload.get("goal_assist")) != goal or bool(payload.get("shot_assist")) == goal:
                issues.add(match_id, "assist_flag_shot_outcome_disagreement", {"shot_id": s["id"], "shot_goal": goal, "pass": payload}, pid)
            if p.get("play_pattern") != s.get("play_pattern"):
                issues.add(match_id, "pass_shot_phase_disagreement", {"pass_pattern": p.get("play_pattern"), "shot_pattern": s.get("play_pattern"), "shot_id": s["id"]}, pid)
            if event_ms(p) > event_ms(s):
                issues.add(match_id, "pass_shot_timestamp_regression", {"shot_id": s["id"]}, pid)
        record = {"pass_id": pid, "shot_id": s["id"] if s else None, "target_ids_json": compact(target_ids), "link_mode": mode,
                  "link_valid": not problems, "link_issues": ";".join(problems), "pass_event": p, "shot_event": s}
        audit.append(record)
        if p and kind(p) == "Pass" and is_messi(p):
            messi.append(record)
    return audit, messi
