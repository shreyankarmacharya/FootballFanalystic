#!/usr/bin/env python3
"""Verify acquisition and write compact fixture/participation and coverage outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

from download_statsbomb import (
    DOCS, MESSI_ID, REVISION, TEAM_ID, atomic_text, file_hashes, read_json,
    select_fixtures, select_seasons, utc_now, validate_file, write_csv, write_json,
)

FIXTURE_FIELDS = [
    "match_id", "match_date", "season_id", "season", "opponent_id", "opponent",
    "home_away", "event_available", "lineup_available", "event_count",
    "messi_lineup_member", "messi_position_interval_count", "messi_starting_xi",
    "messi_substitution_on", "messi_substitution_off", "messi_player_event_count",
    "messi_on_pitch_action_event_count", "messi_participation_status",
    "messi_participation_evidence", "messi_dribble_attempts", "messi_completed_dribbles",
    "zero_completed_dribbles_in_verified_appearance", "notes",
]
COVERAGE_FIELDS = [
    "season_id", "season", "index_all_team_fixtures", "selected_barcelona_fixtures",
    "nominal_full_barcelona_season_fixtures", "unavailable_barcelona_fixture_count",
    "event_files_available", "lineup_files_available", "fixtures_with_both_files",
    "verified_messi_appearances", "verified_messi_nonappearances", "ambiguous_participation",
    "appearances_with_zero_completed_dribbles", "full_barcelona_fixture_coverage",
]
EVENT_PATHS = [
    "team", "player", "position", "location", "timestamp", "period", "index",
    "possession", "possession_team", "play_pattern", "dribble.outcome", "carry.end_location",
    "pass.assisted_shot_id", "pass.shot_assist", "pass.goal_assist", "pass.type", "pass.outcome",
    "shot.key_pass_id", "shot.statsbomb_xg", "shot.type", "shot.outcome", "shot.follows_dribble",
    "substitution.replacement", "substitution.outcome", "tactics.lineup",
    "foul_committed.card", "bad_behaviour.card",
]
# Bench discipline and stoppage annotations alone cannot establish time on pitch.
NON_ACTION_TYPES = {"Bad Behaviour", "Injury Stoppage", "Substitution", "Player On", "Player Off"}


def get_path(record, path):
    for key in path.split("."):
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def valid_interval(position):
    if not isinstance(position, dict):
        return False
    if not isinstance(position.get("from"), str) or not re.fullmatch(r"\d+:\d{2}(?:\.\d+)?", position["from"]):
        return False
    if position.get("from_period") not in (1, 2, 3, 4):
        return False
    end = position.get("to")
    if end is not None and (not isinstance(end, str) or not re.fullmatch(r"\d+:\d{2}(?:\.\d+)?", end)):
        return False
    return end is None or position.get("to_period") in (1, 2, 3, 4)


def participation(lineups, events):
    barcelona = [team for team in lineups if team["team_id"] == TEAM_ID]
    members = [p for team in barcelona for p in team["lineup"] if p["player_id"] == MESSI_ID]
    intervals = [position for player in members for position in player.get("positions", [])]
    own = [e for e in events if e.get("player", {}).get("id") == MESSI_ID and e.get("team", {}).get("id") == TEAM_ID]
    actions = [e for e in own if e["type"]["name"] not in NON_ACTION_TYPES]
    starts = [e for e in events if e["type"]["name"] == "Starting XI" and e.get("team", {}).get("id") == TEAM_ID
              and any(p.get("player", {}).get("id") == MESSI_ID for p in e.get("tactics", {}).get("lineup", []))]
    on = [e for e in events if e["type"]["name"] == "Substitution" and e.get("team", {}).get("id") == TEAM_ID
          and e.get("substitution", {}).get("replacement", {}).get("id") == MESSI_ID]
    off = [e for e in own if e["type"]["name"] == "Substitution"]
    positive_events = bool(actions or starts or on or off)
    notes = []
    if len(members) > 1 or any(not valid_interval(p) for p in intervals):
        status = "ambiguous"
        notes.append("duplicate Messi lineup entries or malformed playing-position intervals")
    elif intervals and positive_events:
        status = "appeared"
    elif not intervals and not positive_events:
        status = "did_not_play"
        if members:
            notes.append("lineup membership without playing intervals or on-pitch event evidence")
        if own:
            notes.append("non-action event annotations alone do not prove participation")
    else:
        status = "ambiguous"
        notes.append("playing-position intervals and event participation evidence disagree")
    dribbles = [e for e in own if e["type"]["name"] == "Dribble"]
    completed = sum(e.get("dribble", {}).get("outcome", {}).get("name") == "Complete" for e in dribbles)
    missing_outcomes = sum(not e.get("dribble", {}).get("outcome") for e in dribbles)
    if missing_outcomes:
        notes.append(f"{missing_outcomes} Messi dribble outcomes absent; completed count requires later review")
    evidence = {
        "lineup_member": bool(members), "positions": intervals,
        "starting_xi_event_ids": [e["id"] for e in starts],
        "substitution_on_event_ids": [e["id"] for e in on],
        "substitution_off_event_ids": [e["id"] for e in off],
        "player_event_count": len(own), "on_pitch_action_event_count": len(actions),
        "first_on_pitch_action_event_id": actions[0]["id"] if actions else None,
    }
    return {
        "messi_lineup_member": bool(members), "messi_position_interval_count": len(intervals),
        "messi_starting_xi": bool(starts), "messi_substitution_on": bool(on), "messi_substitution_off": bool(off),
        "messi_player_event_count": len(own), "messi_on_pitch_action_event_count": len(actions),
        "messi_participation_status": status,
        "messi_participation_evidence": json.dumps(evidence, ensure_ascii=False, separators=(",", ":")),
        # These two small counts distinguish a played match with zero successes
        # from nonparticipation. They are not the production metric table.
        "messi_dribble_attempts": len(dribbles) if status == "appeared" else "",
        "messi_completed_dribbles": completed if status == "appeared" else "",
        "zero_completed_dribbles_in_verified_appearance": status == "appeared" and completed == 0 and not missing_outcomes,
        "notes": "; ".join(notes),
    }


def observe(observations, key, value, match_id, record_id=None):
    if value is None:
        return
    if key not in observations:
        # Large tactics arrays are represented by their length, not copied.
        sample = {"array_length": len(value)} if isinstance(value, list) and len(value) > 4 else value
        observations[key] = {"records_present": 0, "example_match_id": match_id, "example_record_id": record_id, "example_value": sample}
    observations[key]["records_present"] += 1


def run(root):
    raw = root / f"data/raw/statsbomb/{REVISION}"
    status_path = root / "reports/acquisition-status.json"
    write_json(status_path, {"status": "verifying", "source_revision": REVISION, "started_at_utc": utc_now()})
    with (root / "manifests/download-manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest_list = list(csv.DictReader(stream))
    manifest = {r["repository_path"]: r for r in manifest_list}
    if len(manifest) != len(manifest_list):
        raise ValueError("Duplicate file paths in download manifest")
    seasons = select_seasons(read_json(raw / "data/competitions.json"))
    fixtures = select_fixtures(raw, seasons)
    expected_paths = ["data/competitions.json", *DOCS,
                      *(f"data/matches/11/{s['season_id']}.json" for s in seasons),
                      *(f"data/{kind}/{m['match_id']}.json" for m in fixtures for kind in ("events", "lineups"))]
    file_checks, failures, structure_issues = [], [], []
    for path in expected_paths:
        entry = manifest.get(path)
        local = raw / path
        try:
            if not entry or entry["source_revision"] != REVISION or entry["validation_status"] not in (
                    "valid_json_expected_shape", "valid_pdf_envelope", "valid_utf8_text"):
                raise ValueError("Missing manifest entry, wrong revision, or unsuccessful validation")
            size, sha256, git_sha1 = file_hashes(local)
            if entry["local_path"] != local.relative_to(root).as_posix():
                raise ValueError("Manifest local path mismatch")
            if size != int(entry["byte_size"]) or sha256 != entry["sha256"] or git_sha1 != entry["git_blob_sha1"]:
                raise ValueError("File no longer matches its recorded size/checksums")
            if entry["expected_git_blob_sha1"] and (git_sha1 != entry["expected_git_blob_sha1"] or size != int(entry["expected_byte_size"])):
                raise ValueError("File differs from pinned Git tree")
            # Events/lineups are decoded in the match loop below, once per match.
            if not path.startswith(("data/events/", "data/lineups/")):
                validate_file(local, path)
            file_checks.append({"repository_path": path, "byte_size": size, "sha256": sha256, "git_blob_sha1": git_sha1,
                                "pinned_git_tree_verified": bool(entry["expected_git_blob_sha1"]), "status": "passed"})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"repository_path": path, "error": str(exc)})
    write_json(root / "reports/file-integrity.json", {"source_revision": REVISION, "verified_at_utc": utc_now(),
               "expected_file_count": len(expected_paths), "passed_file_count": len(file_checks), "failures": failures,
               "all_passed": not failures, "checks": file_checks})
    available = {r["repository_path"] for r in file_checks}
    fixture_rows, observations, event_types = [], {}, Counter()
    event_total = 0
    for match_number, match in enumerate(fixtures, 1):
        match_id = match["match_id"]
        is_home = match["home_team"]["home_team_id"] == TEAM_ID
        opponent = match["away_team"] if is_home else match["home_team"]
        opponent_side = "away" if is_home else "home"
        event_path, lineup_path = f"data/events/{match_id}.json", f"data/lineups/{match_id}.json"
        has_events, has_lineups = event_path in available, lineup_path in available
        row = {field: "" for field in FIXTURE_FIELDS}
        row.update(match_id=match_id, match_date=match["match_date"], season_id=match["season"]["season_id"],
                   season=match["season"]["season_name"], opponent_id=opponent[f"{opponent_side}_team_id"],
                   opponent=opponent[f"{opponent_side}_team_name"], home_away="home" if is_home else "away",
                   event_available=has_events, lineup_available=has_lineups, messi_participation_status="unavailable",
                   zero_completed_dribbles_in_verified_appearance=False)
        if has_events and has_lineups:
            try:
                events, lineups = read_json(raw / event_path), read_json(raw / lineup_path)
                expected_teams = {TEAM_ID, row["opponent_id"]}
                if not isinstance(events, list) or not events or not all(isinstance(e, dict) for e in events):
                    raise ValueError("Invalid event top-level shape")
                if not isinstance(lineups, list) or len(lineups) != 2 or {t["team_id"] for t in lineups} != expected_teams:
                    raise ValueError("Lineups do not contain both fixture teams")
                if {e.get("team", {}).get("id") for e in events} - {None} != expected_teams:
                    raise ValueError("Event team IDs do not match both fixture teams")
                ids = [e["id"] for e in events]
                if len(set(ids)) != len(ids):
                    raise ValueError("Duplicate event IDs within match")
                for team in lineups:
                    player_ids = [p["player_id"] for p in team["lineup"]]
                    if len(set(player_ids)) != len(player_ids):
                        raise ValueError("Duplicate player IDs within a team lineup")
                    for player in team["lineup"]:
                        for position in player.get("positions", []):
                            for key, value in position.items():
                                observe(observations, f"lineups.lineup.positions.{key}", value, match_id, player["player_id"])
                        for card in player.get("cards", []):
                            for key, value in card.items():
                                observe(observations, f"lineups.lineup.cards.{key}", value, match_id, player["player_id"])
                row.update(event_count=len(events), **participation(lineups, events))
                event_total += len(events)
                for event in events:
                    event_types[event["type"]["name"]] += 1
                    for path in EVENT_PATHS:
                        observe(observations, path, get_path(event, path), match_id, event["id"])
                for side in ("home", "away"):
                    observe(observations, f"matches.{side}_team.managers", match[f"{side}_team"].get("managers"), match_id)
                # Explicitly release this match before loading the next.
                del events, lineups
            except (OSError, ValueError, KeyError, TypeError) as exc:
                structure_issues.append({"match_id": match_id, "error": str(exc)})
                row.update(messi_participation_status="ambiguous", notes=f"Structural verification failed: {exc}")
        else:
            row["notes"] = "event or lineup file missing/invalid; do not classify as nonappearance"
        fixture_rows.append(row)
        if match_number % 100 == 0 or match_number == len(fixtures):
            print(f"Checked {match_number}/{len(fixtures)} matches", flush=True)
    write_csv(root / "manifests/fixtures-appearances.csv", fixture_rows, FIXTURE_FIELDS)
    coverage_rows = []
    for season in seasons:
        matches = [r for r in fixture_rows if r["season_id"] == season["season_id"]]
        coverage_rows.append({
            "season_id": season["season_id"], "season": season["season_name"],
            "index_all_team_fixtures": len(read_json(raw / f"data/matches/11/{season['season_id']}.json")),
            "selected_barcelona_fixtures": len(matches), "nominal_full_barcelona_season_fixtures": 38,
            "unavailable_barcelona_fixture_count": 38 - len(matches),
            "event_files_available": sum(r["event_available"] for r in matches),
            "lineup_files_available": sum(r["lineup_available"] for r in matches),
            "fixtures_with_both_files": sum(r["event_available"] and r["lineup_available"] for r in matches),
            "verified_messi_appearances": sum(r["messi_participation_status"] == "appeared" for r in matches),
            "verified_messi_nonappearances": sum(r["messi_participation_status"] == "did_not_play" for r in matches),
            "ambiguous_participation": sum(r["messi_participation_status"] == "ambiguous" for r in matches),
            "appearances_with_zero_completed_dribbles": sum(r["zero_completed_dribbles_in_verified_appearance"] for r in matches),
            "full_barcelona_fixture_coverage": len(matches) == 38,
        })
    write_csv(root / "reports/season-coverage.csv", coverage_rows, COVERAGE_FIELDS)
    known_gap = {"match_date": "2007-09-26", "season": "2007/2008", "home_team": "Barcelona", "away_team": "Real Zaragoza",
                 "match_id": "", "status": "absent_from_selected_pinned_indexes", "event_available": False, "lineup_available": False,
                 "evidence": "Barcelona played this match; it is absent from all 17 downloaded season indexes. No data reconstructed."}
    if any(m["match_date"] == known_gap["match_date"] and m["home_team"]["home_team_id"] == TEAM_ID
           and m["away_team"]["away_team_name"] == known_gap["away_team"] for m in fixtures):
        known_gap["status"] = "present_in_pinned_indexes"
        known_gap["event_available"] = known_gap["lineup_available"] = "see_fixture_manifest"
    write_csv(root / "reports/known-unavailable-fixtures.csv", [known_gap], list(known_gap))
    write_json(root / "reports/field-observations.json", {
        "source_revision": REVISION, "matches_scanned": len(fixtures), "events_scanned": event_total,
        "scope": "Field presence and examples for acquisition documentation; not a full analytical quality audit.",
        "event_types": dict(sorted(event_types.items())), "fields": observations,
    })
    counts = Counter(r["messi_participation_status"] for r in fixture_rows)
    sizes = {kind: sum(r["byte_size"] for r in file_checks if r["repository_path"].startswith(f"data/{kind}/")) for kind in ("events", "lineups")}
    unexpected_raw = sorted(p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file() and p.relative_to(raw).as_posix() not in set(expected_paths))
    summary = {
        "status": "complete" if not failures and not structure_issues else "incomplete",
        "source_revision": REVISION, "verified_at_utc": utc_now(), "raw_directory": raw.relative_to(root).as_posix(),
        "season_count": len(seasons), "selected_barcelona_fixtures": len(fixtures),
        "expected_fixtures": 524, "fixture_difference_from_expected": len(fixtures) - 524,
        "verified_messi_appearances": counts["appeared"], "verified_messi_nonappearances": counts["did_not_play"],
        "ambiguous_participation": counts["ambiguous"], "unavailable_selected_fixtures": counts["unavailable"],
        "expected_appearances": 519, "appearance_difference_from_expected": counts["appeared"] - 519,
        "appearances_with_zero_completed_dribbles": sum(r["zero_completed_dribbles_in_verified_appearance"] for r in fixture_rows),
        "files_verified": len(file_checks), "expected_files": len(expected_paths),
        "events_files": sum(r["repository_path"].startswith("data/events/") for r in file_checks),
        "lineup_files": sum(r["repository_path"].startswith("data/lineups/") for r in file_checks),
        "total_raw_bytes": sum(r["byte_size"] for r in file_checks), "event_bytes": sizes["events"], "lineup_bytes": sizes["lineups"],
        "pinned_git_tree_verified_files": sum(r["pinned_git_tree_verified"] for r in file_checks),
        "events_scanned": event_total, "duplicate_selected_ids_or_fixtures": 0,
        "failed_files": failures, "structural_issues": structure_issues, "unexpected_raw_files": unexpected_raw,
        "known_unavailable_fixture": known_gap, "full_barcelona_seasons": [r["season"] for r in coverage_rows if r["full_barcelona_fixture_coverage"]],
        "download_manifest_sha256": file_hashes(root / "manifests/download-manifest.csv")[1],
        "fixture_manifest_sha256": file_hashes(root / "manifests/fixtures-appearances.csv")[1],
        "limitations": [
            "Most season indexes omit Barcelona fixtures. Available sample counts are not full-season team totals.",
            "Participation was checked from position intervals plus starting/substitution/action events; interval duration and exact exposure remain to be validated.",
            "The known Zaragoza gap is documented without reconstructed events or provider backfill.",
            "Shot links, all optional-field semantics, score reconstruction, and production metrics require separate analytical validation.",
        ] + ([] if all(r["pinned_git_tree_verified"] for r in file_checks) else ["Pinned Git tree metadata unavailable for some/all files; local SHA-256 verification is recorded separately."]),
    }
    write_json(root / "reports/acquisition-summary.json", summary)
    write_json(status_path, summary)
    lines = ["# StatsBomb acquisition and season coverage", "", f"Verified: {summary['verified_at_utc']}. Status: **{summary['status']}**.", "",
             f"Source: [hudl/open-data at the pinned revision](https://github.com/hudl/open-data/tree/{REVISION}).", "",
             f"Selected {len(fixtures)} Barcelona fixtures across {len(seasons)} La Liga seasons. "
             f"Verified Messi appearances: **{counts['appeared']}**; verified nonappearances: **{counts['did_not_play']}**; "
             f"ambiguous: **{counts['ambiguous']}**; selected fixtures with unavailable files: **{counts['unavailable']}**.", "",
             f"The expected 519 appearances differ by {counts['appeared'] - 519:+d}; the expectation was not used to classify matches. "
             f"There are {summary['appearances_with_zero_completed_dribbles']} verified appearances with zero recorded completed dribbles. "
             "Those remain appearances and are distinct from nonparticipation.", "",
             "| Season | All fixtures in source index | Barcelona available | Messi appeared | Did not play | Ambiguous | Full 38 fixtures |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in coverage_rows:
        lines.append(f"| {r['season']} | {r['index_all_team_fixtures']} | {r['selected_barcelona_fixtures']} | "
                     f"{r['verified_messi_appearances']} | {r['verified_messi_nonappearances']} | {r['ambiguous_participation']} | "
                     f"{'yes' if r['full_barcelona_fixture_coverage'] else 'no'} |")
    lines.extend(["", "## Acquisition integrity", "",
                  f"{len(file_checks)}/{len(expected_paths)} expected source files passed. Total raw size: {summary['total_raw_bytes']:,} bytes "
                  f"({summary['total_raw_bytes']/2**20:,.3f} MiB). Events: {sizes['events']:,} bytes ({sizes['events']/2**20:,.3f} MiB); "
                  f"lineups: {sizes['lineups']:,} bytes ({sizes['lineups']/2**20:,.3f} MiB).",
                  f"Pinned Git tree sizes/blob SHA-1 verified: {summary['pinned_git_tree_verified_files']}/{len(expected_paths)}. "
                  "All passing files also have a SHA-256 checksum. Source JSON and documentation were not rewritten.",
                  f"Missing/failed files: {len(failures)}. Structural issues: {len(structure_issues)}. "
                  f"Duplicate selected match IDs/fixtures: 0. Unexpected raw files: {len(unexpected_raw)}.", "",
                  "## Participation evidence", "",
                  "An appearance requires nonempty, structurally valid playing-position intervals and supporting Starting XI, "
                  "substitution-on/off, or on-pitch action events for Messi (player 5503, Barcelona team 217). "
                  "Lineup membership alone does not prove participation. Empty/absent intervals with no positive event evidence "
                  "are classified as did_not_play; conflicting evidence is ambiguous. Bench discipline alone is not playing evidence. "
                  "The fixture manifest retains the interval objects, relevant starting/substitution event IDs, action counts, and first action ID. "
                  "Zero completed-dribble counts are a small availability distinction, not a production analytical table.", ""])
    exceptions = [r for r in fixture_rows if r["messi_participation_status"] != "appeared"]
    if exceptions:
        lines.extend(["| Match | Date | Opponent | Home/away | Status | Lineup member | Playing intervals |", "| ---: | --- | --- | --- | --- | --- | ---: |"])
        for r in exceptions:
            lines.append(f"| {r['match_id']} | {r['match_date']} | {r['opponent']} | {r['home_away']} | "
                         f"{r['messi_participation_status']} | {r['messi_lineup_member']} | {r['messi_position_interval_count']} |")
        lines.append("")
    lines.extend(["## Coverage limits", "", *[f"- {item}" for item in summary["limitations"]], "",
                  f"Barcelona–Real Zaragoza, 26 September 2007: **{known_gap['status']}**. "
                  "Its absence was checked in the downloaded indexes. "
                  "No replacement match ID or event data was invented. The 38-minus-available column in the CSV counts all unavailable "
                  "Barcelona fixtures; it does not claim that Messi played in them.", "",
                  "Raw inputs are not committed. Publish derived outputs with StatsBomb attribution.", ""])
    atomic_text(root / "reports/season-coverage.md", "\n".join(lines))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("limitations", "known_unavailable_fixture")}, indent=2))
    return 0 if summary["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.resolve()
    try:
        return run(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        write_json(root / "reports/acquisition-status.json", {"status": "incomplete", "source_revision": REVISION,
                   "verified_at_utc": utc_now(), "error": str(exc)})
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        write_json(root / "reports/acquisition-status.json", {"status": "interrupted", "source_revision": REVISION,
                   "verified_at_utc": utc_now(), "resume": "Rerun scripts/verify_statsbomb.py"})
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
