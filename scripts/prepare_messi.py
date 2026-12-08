#!/usr/bin/env python3
"""Prepare and validate the pinned Messi cohort offline, one match at a time."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import uuid

from download_statsbomb import (DOCS, MESSI_ID, REVISION, TEAM_ID, atomic_text, file_hashes,
                               read_json, select_fixtures, select_seasons, validate_file, write_json)
from verify_statsbomb import participation
from messi_preparation import (DRIBBLE_OUTCOMES, NON_ACTIONS, PATTERNS, SHOT_TYPES, VIEWS, Issues,
                               both, build_links, card, compact, dismissal, event_ms, exposure,
                               identity, is_messi, kind, numeric_xg, period_bounds, reconcile_intervals)

OUTPUT_RELATIVE = Path("data/processed")
REPORT_RELATIVE = Path("reports/preparation")


class Tables:
    """Stream fixed-schema CSVs, including empty tables with reviewable headers."""
    def __init__(self, directory):
        self.directory, self.streams, self.writers, self.counts = directory, {}, {}, Counter()
        directory.mkdir(parents=True, exist_ok=True)

    def write(self, name, row):
        if name not in self.writers:
            stream = (self.directory / f"{name}.csv").open("w", encoding="utf-8", newline="")
            self.streams[name] = stream
            self.writers[name] = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            self.writers[name].writeheader()
        self.writers[name].writerow(row)
        self.counts[name] += 1

    def close(self):
        for stream in self.streams.values():
            stream.close()


def context(match):
    home = match["home_team"]["home_team_id"] == TEAM_ID
    opposite = "away" if home else "home"
    opponent = match[f"{opposite}_team"]
    return {"match_id": match["match_id"], "source_revision": REVISION, "season_id": match["season"]["season_id"],
            "season": match["season"]["season_name"], "match_date": match["match_date"],
            "opponent_id": opponent[f"{opposite}_team_id"], "opponent": opponent[f"{opposite}_team_name"],
            "home_away": "home" if home else "away"}


def event_fields(event):
    return {"event_id": event["id"], "event_index": event["index"], "event_type_id": identity(event, "type"),
            "event_type": kind(event), "period": event["period"], "timestamp": event["timestamp"],
            "period_seconds": event_ms(event) / 1000, "minute": event.get("minute"), "second": event.get("second"),
            "team_id": identity(event, "team"), "player_id": identity(event, "player"),
            "player_name": event.get("player", {}).get("name"), "play_pattern_id": identity(event, "play_pattern"),
            "play_pattern": event.get("play_pattern", {}).get("name"), "possession": event.get("possession")}


def sum_eligible(rows, key):
    eligible = [r for r in rows if r[key] is True]
    unknown = any(r[key] is None for r in rows)
    xgs = [r["xg"] for r in eligible if numeric_xg(r.get("xg"))]
    return {"count": None if unknown else len(eligible), "count_known": len(eligible),
            "xg": None if unknown or len(xgs) != len(eligible) else math.fsum(xgs),
            "xg_known": math.fsum(xgs), "missing_xg_count": len(eligible) - len(xgs), "unknown_count": sum(r[key] is None for r in rows)}


def add_metrics(row, shots, assists):
    for view in VIEWS:
        key = view + "_eligible"
        for label, records in (("team", shots), ("messi_own", [s for s in shots if s["shooter_id"] == MESSI_ID]),
                               ("teammates", [s for s in shots if s["shooter_id"] != MESSI_ID])):
            values = sum_eligible(records, key)
            row[f"{view}_{label}_shots"] = values["count"]
            row[f"{view}_{label}_shots_known"] = values["count_known"]
            row[f"{view}_{label}_xg"] = values["xg"]
            row[f"{view}_{label}_xg_known"] = values["xg_known"]
        values = sum_eligible(assists, key)
        row[f"{view}_messi_shot_assists"] = values["count"]
        row[f"{view}_messi_shot_assists_known"] = values["count_known"]
        row[f"{view}_messi_assisted_xg"] = values["xg"]
        row[f"{view}_messi_assisted_xg_known"] = values["xg_known"]
        for goal, name in ((True, "goal_assists"), (False, "nongoal_shot_assists")):
            row[f"{view}_messi_{name}"] = None if values["unknown_count"] else sum(a[key] is True and a["shot_goal"] is goal for a in assists)
        row[f"{view}_unresolved_shot_eligibility_count"] = sum(s[key] is None for s in shots)
        row[f"{view}_unresolved_assist_eligibility_count"] = values["unknown_count"]
        row[f"{view}_team_missing_xg_count"] = sum_eligible(shots, key)["missing_xg_count"]
        row[f"{view}_assists_missing_xg_count"] = values["missing_xg_count"]


def check_sources(root, tables):
    path = root / "manifests/download-manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if len({r["repository_path"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate source paths in acquisition manifest")
    if read_json(root / "reports/acquisition-status.json").get("status") != "complete":
        raise ValueError("Acquisition is not marked complete; existing outputs were not changed")
    total = 0
    for r in manifest:
        expected_local = Path(f"data/raw/statsbomb/{REVISION}") / r["repository_path"]
        if r["source_revision"] != REVISION or r["local_path"] != expected_local.as_posix():
            raise ValueError("Unexpected revision/local source path")
        size, sha256, blob = file_hashes(root / expected_local)
        if (size, sha256, blob) != (int(r["byte_size"]), r["sha256"], r["git_blob_sha1"]):
            raise ValueError(f"Source hash/size changed: {expected_local}")
        if (size, blob) != (int(r["expected_byte_size"]), r["expected_git_blob_sha1"]):
            raise ValueError(f"Source differs from pinned Git inventory: {expected_local}")
        # Event/lineup JSONs are decoded and checked during the match loop.
        if not r["repository_path"].startswith(("data/events/", "data/lineups/")):
            validate_file(root / expected_local, r["repository_path"])
        tables.write("input_integrity", {"source_revision": REVISION, "repository_path": r["repository_path"],
                     "local_path": r["local_path"], "byte_size": size, "sha256": sha256, "git_blob_sha1": blob, "verified": True})
        total += size
    return manifest, total


def audit_events(events, lineups, match_id, opponent_id, issues, database):
    ids, indexes = set(), set()
    previous = None
    for e in events:
        try:
            event_uuid = uuid.UUID(e["id"]).bytes
            if e["id"] in ids or e["index"] in indexes:
                raise ValueError("Duplicate event ID/index within match")
            ids.add(e["id"])
            indexes.add(e["index"])
            database.execute("INSERT INTO events VALUES (?, ?)", (event_uuid, match_id))
            event_ms(e)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Event UUID reused across matches: {e['id']}") from exc
        if previous:
            if e["index"] <= previous["index"] or e["period"] < previous["period"]:
                raise ValueError(f"Non-increasing source event index/period in {match_id}")
            if e["period"] == previous["period"] and event_ms(e) < event_ms(previous):
                issues.add(match_id, "source_timestamp_regression", {"previous_event_id": previous["id"],
                           "previous_index": previous["index"], "previous_timestamp": previous["timestamp"],
                           "previous_type": kind(previous), "index": e["index"], "timestamp": e["timestamp"], "event_type": kind(e)}, e["id"])
        previous = e
    if {t["team_id"] for t in lineups} != {TEAM_ID, opponent_id} or len(lineups) != 2:
        raise ValueError(f"Lineup teams do not match fixture {match_id}")
    if {identity(e, "team") for e in events} - {None} != {TEAM_ID, opponent_id}:
        raise ValueError(f"Event teams do not match fixture {match_id}")
    lineup_ids = {t["team_id"]: {p["player_id"] for p in t["lineup"]} for t in lineups}
    for t in lineups:
        if len(lineup_ids[t["team_id"]]) != len(t["lineup"]):
            raise ValueError("Duplicate player within lineup")
    for e in events:
        if identity(e, "player") is not None and identity(e, "player") not in lineup_ids.get(identity(e, "team"), set()):
            issues.add(match_id, "event_player_not_in_team_lineup", {"player": e.get("player"), "team": e.get("team")}, e["id"], "unresolved")
    return len(events)


def prepare_match(match, events, lineups, previous, tables, issues, database):
    ctx = context(match)
    mid, issue_start = match["match_id"], len(issues.rows)
    audit_events(events, lineups, mid, ctx["opponent_id"], issues, database)
    observed = participation(lineups, events)
    status = observed["messi_participation_status"]
    if status != previous["messi_participation_status"]:
        issues.add(mid, "acquisition_participation_disagreement", {"previous": previous["messi_participation_status"], "observed": status}, severity="unresolved")
    appeared = status == "appeared"
    if status == "ambiguous":
        issues.add(mid, "participation_unresolved", observed, severity="unresolved")
    player = next((p for t in lineups if t["team_id"] == TEAM_ID for p in t["lineup"] if p["player_id"] == MESSI_ID), {})
    positions = player.get("positions", [])
    bounds = period_bounds(events, mid, issues)
    intervals = reconcile_intervals(positions, events, bounds, mid, issues) if appeared else []
    timing_codes = {"period_boundary_unresolved", "period_duration_unresolved", "position_interval_unresolved",
                    "participation_boundary_unresolved", "unreconciled_participation_transition", "starting_xi_interval_disagreement",
                    "permanent_exit_tactical_lineup_conflict"}
    timing_ok = appeared and bool(intervals) and not any(r["code"] in timing_codes for r in issues.rows[issue_start:])
    for number, pos in enumerate(positions, 1):
        tables.write("position_intervals", {**ctx, "position_row": number, "raw_position_json": compact(pos)})
    for number, interval in enumerate(intervals, 1):
        tables.write("playing_intervals", {**ctx, "interval_number": number, **interval.row()})
    for period, b in bounds.items():
        tables.write("periods", {**ctx, "period": period, "start_ms": b["start_ms"], "end_ms": b["end_ms"],
                     "duration_seconds": (b["end_ms"] - b["start_ms"]) / 1000 if b["valid"] else None,
                     "boundary_status": "reconciled" if b["valid"] else "unresolved",
                     "start_events_json": compact(b["starts"]), "end_events_json": compact(b["ends"])})
    for e in events:
        relevant = (kind(e) in ("Half Start", "Half End") or
                    identity(e, "team") == TEAM_ID and (kind(e) == "Starting XI" or
                    kind(e) == "Tactical Shift" and any(p.get("player", {}).get("id") == MESSI_ID for p in e.get("tactics", {}).get("lineup", [])) or
                    kind(e) == "Substitution" and e.get("substitution", {}).get("replacement", {}).get("id") == MESSI_ID or
                    is_messi(e) and (kind(e) in ("Substitution", "Player Off", "Player On") or bool(card(e)))))
        if relevant:
            tables.write("boundary_events", {**ctx, **event_fields(e), "raw_event_json": compact(e)})
    for c in player.get("cards", []):
        if c.get("card_type") in ("Red Card", "Second Yellow") and not any(dismissal(e) and is_messi(e) for e in events):
            issues.add(mid, "lineup_dismissal_without_event", c, severity="unresolved")
            timing_ok = False
    elapsed = sum(i.end_ms - i.start_ms for i in intervals) / 1000 if timing_ok else None
    dribbles = []
    for e in events:
        b = bounds[e["period"]]
        if b["valid"] and (event_ms(e) < b["start_ms"] or event_ms(e) > b["end_ms"]):
            issues.add(mid, "event_clock_outside_period", {"period": e["period"], "timestamp": e["timestamp"], "period_end_ms": b["end_ms"],
                       "event_type": kind(e), "team_id": identity(e, "team"), "player_id": identity(e, "player")}, e["id"])
        if not is_messi(e):
            continue
        inside, clock_inside = exposure(e, intervals, appeared, timing_ok)
        is_action = kind(e) not in NON_ACTIONS
        mismatch = inside is not None and inside != clock_inside
        if inside is False and is_action:
            issues.add(mid, "messi_action_outside_participation", {"index": e["index"], "period": e["period"], "type": kind(e)}, e["id"], "unresolved")
        if mismatch and is_action:
            issues.add(mid, "messi_event_clock_order_exposure_disagreement", {"inside_by_order": inside, "inside_by_clock": clock_inside, "type": kind(e)}, e["id"])
        tables.write("messi_event_audit", {**ctx, **event_fields(e), "in_messi_intervals": inside,
                     "clock_in_messi_intervals": clock_inside, "clock_order_disagreement": mismatch, "is_on_pitch_action": is_action})
        if kind(e) == "Dribble":
            outcome = e.get("dribble", {}).get("outcome", {})
            known = bool(outcome) and DRIBBLE_OUTCOMES.get(outcome.get("id")) == outcome.get("name")
            if not known:
                issues.add(mid, "dribble_outcome_unknown_or_inconsistent", {"raw": e.get("dribble")}, e["id"], "unresolved")
            record = {**ctx, **event_fields(e), "in_messi_intervals": inside,
                      "outcome_id": outcome.get("id"), "outcome": outcome.get("name"), "outcome_verified": known,
                      "complete": outcome.get("id") == 8 if known else None, "raw_event_json": compact(e)}
            tables.write("dribbles", record)
            dribbles.append(record)
    shot_records, shot_by_id = [], {}
    for e in events:
        if kind(e) != "Shot":
            continue
        value = e.get("shot", {}).get("statsbomb_xg")
        if not numeric_xg(value):
            issues.add(mid, "shot_xg_missing_or_invalid", {"value": value, "present": "statsbomb_xg" in e.get("shot", {})}, e["id"], "unresolved")
        typ, pattern = e.get("shot", {}).get("type", {}), e.get("play_pattern", {})
        if SHOT_TYPES.get(typ.get("id")) != typ.get("name") or not typ:
            issues.add(mid, "shot_type_unknown_or_inconsistent", {"shot_type": typ}, e["id"], "unresolved")
        if PATTERNS.get(pattern.get("id")) != pattern.get("name") or not pattern:
            issues.add(mid, "shot_phase_unknown_or_inconsistent", {"play_pattern": pattern}, e["id"], "unresolved")
        if typ.get("id") in (61, 62) and pattern.get("id") != (2 if typ["id"] == 61 else 3):
            issues.add(mid, "direct_setpiece_shot_phase_disagreement", {"shot_type": typ, "play_pattern": pattern}, e["id"])
        if identity(e, "team") != TEAM_ID:
            continue
        inside, clock_inside = exposure(e, intervals, appeared, timing_ok)
        if inside != clock_inside and inside is not None:
            issues.add(mid, "shot_clock_order_exposure_disagreement", {"inside_by_order": inside, "inside_by_clock": clock_inside}, e["id"])
        record = {**ctx, **event_fields(e), "shooter_id": identity(e, "player"), "is_messi_own_shot": identity(e, "player") == MESSI_ID,
                  "shot_type_id": typ.get("id"), "shot_type": typ.get("name"),
                  "shot_outcome": e.get("shot", {}).get("outcome", {}).get("name"), "xg": value, "xg_valid": numeric_xg(value),
                  "in_messi_intervals": inside, "clock_in_messi_intervals": clock_inside}
        for view, (eligible, reason) in shot_filter_for(e).items():
            record[f"{view}_shot_filter_eligible"] = eligible
            record[f"{view}_eligible"] = both(inside, eligible)
            record[f"{view}_exclusion_reasons"] = ";".join(x for x in (reason, "outside_messi_intervals" if inside is False else "participation_unresolved" if inside is None else "") if x)
        record["raw_event_json"] = compact(e)
        tables.write("barcelona_shots", record)
        shot_records.append(record)
        shot_by_id[e["id"]] = record
    link_audit, pass_links = build_links(events, mid, issues)
    for link in link_audit:
        p, s = link["pass_event"], link["shot_event"]
        tables.write("link_audit", {**ctx, **{k: v for k, v in link.items() if k not in ("pass_event", "shot_event")},
                     "pass_team_id": identity(p, "team") if p else None, "pass_player_id": identity(p, "player") if p else None,
                     "shot_team_id": identity(s, "team") if s else None, "shot_player_id": identity(s, "player") if s else None,
                     "pass_raw_json": compact(p), "shot_raw_json": compact(s)})
    assists = []
    for link in pass_links:
        p, s = link["pass_event"], link["shot_event"]
        payload = p.get("pass", {})
        p_inside = exposure(p, intervals, appeared, timing_ok)[0]
        s_inside = exposure(s, intervals, appeared, timing_ok)[0] if s else None
        if s and p_inside != s_inside:
            issues.add(mid, "assist_exposure_boundary_mismatch", {"shot_id": s["id"], "pass_inside": p_inside, "shot_inside": s_inside}, p["id"], "unresolved")
        record = {**ctx, "pass_id": p["id"], "pass_index": p["index"], "pass_period": p["period"], "pass_timestamp": p["timestamp"],
                  "pass_period_seconds": event_ms(p) / 1000, "pass_play_pattern_id": identity(p, "play_pattern"),
                  "pass_play_pattern": p.get("play_pattern", {}).get("name"), "pass_type_json": compact(payload.get("type")),
                  "pass_shot_assist_json": compact(payload["shot_assist"]) if "shot_assist" in payload else "absent",
                  "pass_goal_assist_json": compact(payload["goal_assist"]) if "goal_assist" in payload else "absent",
                  "pass_assisted_shot_id": payload.get("assisted_shot_id"), "shot_id": s["id"] if s else None,
                  "shot_index": s["index"] if s else None, "shot_period": s["period"] if s else None,
                  "shot_timestamp": s["timestamp"] if s else None, "shot_period_seconds": event_ms(s) / 1000 if s else None,
                  "shot_play_pattern_id": identity(s, "play_pattern") if s else None,
                  "shot_play_pattern": s.get("play_pattern", {}).get("name") if s else None,
                  "shot_type_json": compact(s.get("shot", {}).get("type")) if s else None,
                  "shot_key_pass_id": s.get("shot", {}).get("key_pass_id") if s else None,
                  "shooter_id": identity(s, "player") if s else None,
                  "shot_goal": s.get("shot", {}).get("outcome", {}).get("name") == "Goal" if s else None,
                  "xg": s.get("shot", {}).get("statsbomb_xg") if s else None,
                  "pass_in_messi_intervals": p_inside, "shot_in_messi_intervals": s_inside,
                  "link_valid": link["link_valid"], "link_mode": link["link_mode"], "link_issues": link["link_issues"],
                  "target_ids_json": link["target_ids_json"]}
        filters = shot_filter_for(s) if s and kind(s) == "Shot" else {v: (None, "linked_shot_unresolved") for v in VIEWS}
        for view, (shot_eligible, reason) in filters.items():
            eligible = both(p_inside, s_inside, shot_eligible) if link["link_valid"] else None if p_inside is not False else False
            # A boundary-crossing pair has no verified common exposure. It is
            # retained for review, rather than silently counted or discarded.
            if s and p_inside != s_inside and shot_eligible is not False:
                eligible = None
            record[f"{view}_shot_filter_eligible"] = shot_eligible
            record[f"{view}_eligible"] = eligible
            record[f"{view}_exclusion_reasons"] = ";".join(x for x in (reason, link["link_issues"],
                "outside_messi_intervals" if p_inside is False or s_inside is False else "participation_unresolved" if p_inside is None or s_inside is None else "",
                "exposure_boundary_mismatch" if s and p_inside != s_inside else "") if x)
        record.update(pass_raw_json=compact(p), shot_raw_json=compact(s))
        tables.write("shot_assisting_passes", record)
        assists.append(record)
    tables.write("match_context", {**ctx, "participation_status": status, "raw_match_json": compact(match),
                 "messi_lineup_json": compact(player), "participation_evidence_json": observed["messi_participation_evidence"]})
    row = {**ctx, "participation_status": status, "kick_off": match.get("kick_off"), "match_week": match.get("match_week"),
           "home_score": match.get("home_score"), "away_score": match.get("away_score"),
           "messi_elapsed_seconds": elapsed, "messi_elapsed_minutes": elapsed / 60 if elapsed is not None else None,
           "messi_elapsed_seconds_known": sum(i.end_ms - i.start_ms for i in intervals if i.status == "reconciled") / 1000,
           "messi_elapsed_minutes_known": sum(i.end_ms - i.start_ms for i in intervals if i.status == "reconciled") / 60000,
           "exposure_status": "reconciled" if timing_ok else "not_applicable" if status == "did_not_play" else "unresolved",
           "playing_interval_count": len(intervals), "position_interval_count": len(positions),
           "recorded_dribble_attempts": len(dribbles), "dribble_attempts": len(dribbles) if appeared and all(d["in_messi_intervals"] is True for d in dribbles) else None,
           "completed_dribbles": sum(d["complete"] is True for d in dribbles),
           "incomplete_dribbles": sum(d["complete"] is False for d in dribbles),
           "unknown_dribble_outcomes": sum(not d["outcome_verified"] for d in dribbles)}
    if row["unknown_dribble_outcomes"] or row["dribble_attempts"] is None:
        row["completed_dribbles"] = row["incomplete_dribbles"] = None
    row["dribble_success_rate"] = row["completed_dribbles"] / row["dribble_attempts"] if row["dribble_attempts"] and row["completed_dribbles"] is not None else None
    add_metrics(row, shot_records, assists)
    # Cross-check against the counts recorded when the files were verified.
    if appeared and (str(len(dribbles)) != previous["messi_dribble_attempts"] or
                     str(sum(d["complete"] is True for d in dribbles)) != previous["messi_completed_dribbles"]):
        issues.add(mid, "acquisition_dribble_count_disagreement", {"previous_attempts": previous["messi_dribble_attempts"],
                   "previous_complete": previous["messi_completed_dribbles"]}, severity="unresolved")
    match_issues = issues.rows[issue_start:]
    row["quality_flags"] = ";".join(sorted({r["code"] for r in match_issues if r["severity"] != "info"}))
    row["unresolved_issue_count"] = sum(r["severity"] == "unresolved" for r in match_issues)
    if appeared:
        tables.write("matches", row)
    else:
        # Nonappearances have no analytical zero values; retain source evidence.
        tables.write("nonappearances", {**ctx, "participation_status": status,
                     "lineup_member": observed["messi_lineup_member"], "position_interval_count": len(positions),
                     "player_event_count": observed["messi_player_event_count"],
                     "participation_evidence_json": observed["messi_participation_evidence"], "quality_flags": row["quality_flags"]})
    return row, status, len(events)


def shot_filter_for(event):
    # Kept as a named boundary for tests of the orchestration.
    from messi_preparation import shot_filter
    return shot_filter(event)


def run(root):
    output, report = root / OUTPUT_RELATIVE, root / REPORT_RELATIVE
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "status.json", {"status": "running", "source_revision": REVISION})
    issues, counts = Issues(), Counter()
    tables = Tables(output)
    protected = [p for folder in ("manifests", "reports") for p in (root / folder).rglob("*")
                 if p.is_file() and not p.is_relative_to(report)]
    protected.extend(root / path for path in ("scripts/download_statsbomb.py", "scripts/verify_statsbomb.py", "tests/test_acquisition.py"))
    protected_hashes = {p.relative_to(root).as_posix(): file_hashes(p)[1] for p in protected}
    try:
        manifest, total_bytes = check_sources(root, tables)
        raw = root / f"data/raw/statsbomb/{REVISION}"
        seasons = select_seasons(read_json(raw / "data/competitions.json"))
        fixtures = select_fixtures(raw, seasons)
        expected_paths = {"data/competitions.json", *DOCS, *(f"data/matches/11/{s['season_id']}.json" for s in seasons),
                          *(f"data/{t}/{m['match_id']}.json" for m in fixtures for t in ("events", "lineups"))}
        if {r["repository_path"] for r in manifest} != expected_paths:
            raise ValueError("Source manifest does not equal selected pinned input scope")
        actual_paths = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
        if actual_paths != expected_paths:
            raise ValueError("Raw directory contains missing or unexpected files")
        with (root / "manifests/fixtures-appearances.csv").open(encoding="utf-8", newline="") as stream:
            previous_rows = list(csv.DictReader(stream))
        previous = {int(r["match_id"]): r for r in previous_rows}
        if len(previous) != len(previous_rows) or set(previous) != {m["match_id"] for m in fixtures}:
            raise ValueError("Acquisition fixture manifest has duplicate/missing/extra match IDs")
        # Disk-backed uniqueness keeps memory independent of total event count.
        with tempfile.TemporaryDirectory(prefix="messi-preparation-") as temp:
            with sqlite3.connect(str(Path(temp) / "event-ids.sqlite")) as database:
                database.execute("PRAGMA journal_mode=OFF")
                database.execute("CREATE TABLE events (event_id BLOB PRIMARY KEY, match_id INTEGER) WITHOUT ROWID")
                for number, match in enumerate(fixtures, 1):
                    mid = match["match_id"]
                    events = read_json(raw / f"data/events/{mid}.json")
                    lineups = read_json(raw / f"data/lineups/{mid}.json")
                    row, status, event_count = prepare_match(match, events, lineups, previous[mid], tables, issues, database)
                    counts[status] += 1
                    counts["events"] += event_count
                    if status == "appeared" and row["completed_dribbles"] == 0:
                        counts["zero_completed_dribble_appearances"] += 1
                    if status == "appeared" and row["dribble_attempts"] == 0:
                        counts["zero_attempt_appearances"] += 1
                    del events, lineups
                    if number % 100 == 0 or number == len(fixtures):
                        print(f"Prepared {number}/{len(fixtures)} fixtures", flush=True)
        for issue in issues.rows:
            tables.write("issues", issue)
        if not issues.rows:
            # A zero-row issue CSV still has a schema.
            stream = (output / "issues.csv").open("w", encoding="utf-8", newline="")
            csv.writer(stream, lineterminator="\n").writerow(["match_id", "event_id", "severity", "code", "detail_json"])
            stream.close()
        tables.close()
        changed = [path for path, digest in protected_hashes.items() if file_hashes(root / path)[1] != digest]
        if changed:
            raise ValueError(f"Acquisition files unexpectedly changed: {changed}")
        provenance = {"source_revision": REVISION, "source": "https://github.com/hudl/open-data",
                      "source_file_count": len(manifest), "source_bytes": total_bytes, "events_scanned": counts["events"],
                      "appearance_counts": dict(counts), "views": list(VIEWS),
                      "source_manifest_sha256": file_hashes(root / "manifests/download-manifest.csv")[1],
                      "fixture_manifest_sha256": file_hashes(root / "manifests/fixtures-appearances.csv")[1],
                      "preserved_acquisition_sha256": protected_hashes,
                      "code_sha256": {p.name: file_hashes(p)[1] for p in (root / "scripts").glob("*messi*.py")},
                      "table_row_counts": dict(sorted(tables.counts.items())),
                      "table_sha256": {p.name: file_hashes(p)[1] for p in sorted(output.glob("*.csv"))}}
        write_json(output / "provenance.json", provenance)
        from validate_messi_preparation import validate
        result = validate(root)
        write_json(report / "status.json", {"status": result["status"], "source_revision": REVISION,
                   "match_rows": counts["appeared"], "nonappearance_rows": counts["did_not_play"],
                   "unresolved_issues": result["unresolved_issue_count"], "validation_errors": result["error_count"]})
        print(json.dumps({"status": result["status"], "row_counts": dict(tables.counts), "validation_errors": result["error_count"],
                          "unresolved_issues": result["unresolved_issue_count"]}, indent=2))
        return 0 if result["error_count"] == 0 else 1
    finally:
        tables.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.resolve()
    try:
        return run(root)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        write_json(root / REPORT_RELATIVE / "status.json", {"status": "failed", "source_revision": REVISION, "error": str(exc)})
        print(f"PREPARATION FAILED: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        write_json(root / REPORT_RELATIVE / "status.json", {"status": "interrupted", "source_revision": REVISION})
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
