#!/usr/bin/env python3
"""Independently check prepared CSVs against the pinned source; never download."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

from download_statsbomb import REVISION, TEAM_ID, MESSI_ID, atomic_text, file_hashes, read_json, write_json
from messi_preparation import VIEWS, clock_ms, numeric_xg


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def tri(value):
    if value not in ("True", "False", ""):
        raise ValueError(f"Invalid tri-state CSV value {value!r}")
    return {"True": True, "False": False, "": None}[value]


def equal_number(actual, expected):
    if expected is None:
        return actual == ""
    return actual != "" and math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10)


def raw_filter(event, view):
    """The shot filters written a second time, without calling the preparation code."""
    typ, phase = event.get("shot", {}).get("type", {}), event.get("play_pattern", {})
    if typ.get("id") == 88 or typ.get("name") == "Penalty":
        return False
    if view == VIEWS[1] and (typ.get("id") in (61, 62) or typ.get("name") in ("Corner", "Free Kick")
                            or phase.get("id") in (2, 3) or phase.get("name") in ("From Corner", "From Free Kick")):
        return False
    types = {61: "Corner", 62: "Free Kick", 87: "Open Play", 88: "Penalty"}
    patterns = {1: "Regular Play", 2: "From Corner", 3: "From Free Kick", 4: "From Throw In", 5: "Other",
                6: "From Counter", 7: "From Goal Kick", 8: "From Keeper", 9: "From Kick Off"}
    if not typ or types.get(typ.get("id")) != typ.get("name"):
        return None
    if view == VIEWS[1] and (not phase or patterns.get(phase.get("id")) != phase.get("name")):
        return None
    return True


def all_true(values):
    return False if any(x is False for x in values) else None if any(x is None for x in values) else True


def validate(root):
    output, report = root / "data/processed", root / "reports/preparation"
    report.mkdir(parents=True, exist_ok=True)
    checks, failures = Counter(), []

    def check(label, condition, match_id=None, details=None):
        checks[label] += 1
        if not condition:
            failures.append({"check": label, "match_id": match_id, "details": details})

    provenance = read_json(output / "provenance.json")
    issues = list(rows(output / "issues.csv"))
    issues_by_match = defaultdict(list)
    for issue in issues:
        issues_by_match[int(issue["match_id"])].append(issue)
    warning_types = defaultdict(Counter)
    metric_clock_flags = []
    for name, digest in provenance["table_sha256"].items():
        check("prepared_table_sha256", file_hashes(output / name)[1] == digest, details=name)
    for name, digest in provenance["preserved_acquisition_sha256"].items():
        check("acquisition_outputs_unchanged", file_hashes(root / name)[1] == digest, details=name)
    for name, digest in provenance["code_sha256"].items():
        check("preparation_code_sha256", file_hashes(root / "scripts" / name)[1] == digest, details=name)
    fixture_list = list(rows(root / "manifests/fixtures-appearances.csv"))
    fixtures = {int(r["match_id"]): r for r in fixture_list}
    check("unique_fixture_ids", len(fixtures) == len(fixture_list))
    match_list = list(rows(output / "matches.csv"))
    matches = {int(r["match_id"]): r for r in match_list}
    non_list = list(rows(output / "nonappearances.csv"))
    non = {int(r["match_id"]): r for r in non_list}
    contexts = {int(r["match_id"]): r for r in rows(output / "match_context.csv")}
    appeared = {mid for mid, r in fixtures.items() if r["messi_participation_status"] == "appeared"}
    absent = {mid for mid, r in fixtures.items() if r["messi_participation_status"] == "did_not_play"}
    check("appearance_manifest_ids", set(matches) == appeared and len(matches) == len(match_list))
    check("nonappearance_manifest_ids", set(non) == absent and len(non) == len(non_list))
    check("all_fixture_context_ids", set(contexts) == set(fixtures))
    check("appearances_nonappearances_disjoint", not set(matches) & set(non))
    # Expectations are tests, never row-selection logic.
    for label, actual, expected in (("expected_fixture_count", len(fixtures), 524), ("expected_appearance_count", len(matches), 519),
                                    ("expected_nonappearance_count", len(non), 5), ("expected_source_file_count", provenance["source_file_count"], 1073),
                                    ("expected_source_byte_count", provenance["source_bytes"], 1706931950)):
        check(label, actual == expected, details={"actual": actual, "expected": expected})
    grouped = {}
    for name in ("playing_intervals", "position_intervals", "periods", "dribbles", "barcelona_shots", "shot_assisting_passes", "link_audit"):
        group = defaultdict(list)
        count = 0
        for row in rows(output / f"{name}.csv"):
            mid = int(row["match_id"])
            check("support_match_and_revision", mid in fixtures and row["source_revision"] == REVISION, mid, name)
            group[mid].append(row)
            count += 1
        grouped[name] = group
        check("support_row_counts", count == provenance["table_row_counts"][name], details=name)
    raw = root / f"data/raw/statsbomb/{REVISION}"
    event_count = 0
    expected_messi_audit = {}
    for number, (mid, fixture) in enumerate(fixtures.items(), 1):
        events = read_json(raw / f"data/events/{mid}.json")
        by_id = {e["id"]: e for e in events}
        check("source_event_ids_unique_within_match", len(by_id) == len(events), mid)
        event_count += len(events)
        expected_regressions = {b["id"] for a, b in zip(events, events[1:]) if a["period"] == b["period"] and clock_ms(a["timestamp"]) > clock_ms(b["timestamp"])}
        check("timestamp_regressions_all_flagged", expected_regressions == {r["event_id"] for r in issues_by_match[mid] if r["code"] == "source_timestamp_regression"}, mid)
        candidate_assist_ids = {e.get("shot", {}).get("key_pass_id") for e in events}
        for issue in issues_by_match[mid]:
            e = by_id.get(issue["event_id"])
            if e and issue["severity"] == "warning":
                warning_types[issue["code"]][e["type"]["name"]] += 1
                if issue["code"] in ("event_clock_outside_period", "messi_event_clock_order_exposure_disagreement"):
                    own = e.get("player", {}).get("id") == MESSI_ID and e.get("team", {}).get("id") == TEAM_ID
                    relevant = (e["type"]["name"] == "Shot" and e.get("team", {}).get("id") == TEAM_ID or
                                own and (e["type"]["name"] == "Dribble" or e["id"] in candidate_assist_ids or
                                bool(e.get("pass", {}).get("assisted_shot_id") or e.get("pass", {}).get("shot_assist") or e.get("pass", {}).get("goal_assist"))))
                    if relevant:
                        metric_clock_flags.append({"match_id": mid, "event_id": e["id"], "code": issue["code"]})
        expected_messi_audit[mid] = {e["id"] for e in events if e.get("team", {}).get("id") == TEAM_ID and e.get("player", {}).get("id") == MESSI_ID}
        ints = grouped["playing_intervals"][mid]
        match = matches.get(mid)
        status_resolved = bool(match) and match["exposure_status"] == "reconciled"
        per_period = defaultdict(list)
        for r in ints:
            if r["status"] != "reconciled":
                continue
            period = int(r["period"])
            start, end = int(r["start_ms"]), int(r["end_ms"])
            a, z = by_id.get(r["start_event_id"]), by_id.get(r["end_event_id"])
            check("interval_boundary_ids_and_timestamps", bool(a and z) and a["period"] == z["period"] == period
                  and clock_ms(a["timestamp"]) == start and clock_ms(z["timestamp"]) == end, mid)
            check("interval_nonnegative_duration", end >= start and equal_number(r["elapsed_seconds"], (end - start) / 1000), mid)
            if a and z:
                check("interval_boundary_event_order", int(r["start_index"]) == a["index"] + (a["type"]["name"] != "Half Start")
                      and int(r["end_index_exclusive"]) == z["index"] + (z["type"]["name"] == "Half End"), mid)
            per_period[period].append(r)
        for period, records in per_period.items():
            for a, b in zip(records, records[1:]):
                check("intervals_disjoint_merged", int(a["end_ms"]) < int(b["start_ms"]) and int(a["end_index_exclusive"]) <= int(b["start_index"]), mid)
        if match and status_resolved:
            duration = sum(int(i["end_ms"]) - int(i["start_ms"]) for i in ints) / 1000
            check("exposure_sum_and_units", equal_number(match["messi_elapsed_seconds"], duration) and equal_number(match["messi_elapsed_minutes"], duration / 60), mid)
        if match:
            known_duration = sum(int(i["end_ms"]) - int(i["start_ms"]) for i in ints if i["status"] == "reconciled") / 1000
            check("verified_partial_exposure_sum", equal_number(match["messi_elapsed_seconds_known"], known_duration)
                  and equal_number(match["messi_elapsed_minutes_known"], known_duration / 60), mid)
            check("unresolved_exposure_missing", status_resolved or match["messi_elapsed_seconds"] == match["messi_elapsed_minutes"] == "", mid)

        def inside(e):
            if mid in non:
                return False
            verified = any(int(i["period"]) == e["period"] and int(i["start_index"]) <= e["index"] < int(i["end_index_exclusive"])
                           for i in ints if i["status"] == "reconciled")
            return True if verified else False if status_resolved else None

        expected_dribbles = {e["id"] for e in events if e.get("player", {}).get("id") == MESSI_ID
                             and e.get("team", {}).get("id") == TEAM_ID and e["type"]["name"] == "Dribble"}
        dr = grouped["dribbles"][mid]
        check("all_raw_messi_dribbles_retained", {r["event_id"] for r in dr} == expected_dribbles and len(dr) == len(expected_dribbles), mid)
        for r in dr:
            e = by_id[r["event_id"]]
            check("dribble_raw_fidelity_and_exposure", json.loads(r["raw_event_json"]) == e and tri(r["in_messi_intervals"]) == inside(e), mid, e["id"])
            outcome = e.get("dribble", {}).get("outcome", {})
            complete = True if outcome == {"id": 8, "name": "Complete"} else False if outcome == {"id": 9, "name": "Incomplete"} else None
            check("dribble_outcome_matches_raw", tri(r["complete"]) == complete and tri(r["outcome_verified"]) == (complete is not None)
                  and r["outcome_id"] == str(outcome.get("id", "")) and r["outcome"] == outcome.get("name", ""), mid, e["id"])
        if match:
            complete = sum(r["complete"] == "True" for r in dr)
            incomplete = sum(r["complete"] == "False" for r in dr)
            unknown = sum(r["outcome_verified"] != "True" for r in dr)
            verified_dribbles = all(tri(r["in_messi_intervals"]) is True for r in dr)
            check("dribble_match_event_counts", equal_number(match["recorded_dribble_attempts"], len(dr))
                  and equal_number(match["dribble_attempts"], len(dr) if verified_dribbles else None)
                  and equal_number(match["completed_dribbles"], complete if verified_dribbles and not unknown else None)
                  and equal_number(match["incomplete_dribbles"], incomplete if verified_dribbles and not unknown else None)
                  and equal_number(match["unknown_dribble_outcomes"], unknown), mid)
            rate = complete / len(dr) if verified_dribbles and not unknown and dr else None
            check("dribble_rate_zero_attempt_missing", equal_number(match["dribble_success_rate"], rate), mid)
        shots = grouped["barcelona_shots"][mid]
        expected_shots = {e["id"] for e in events if e["type"]["name"] == "Shot" and e.get("team", {}).get("id") == TEAM_ID}
        check("all_raw_barcelona_shots_retained", {r["event_id"] for r in shots} == expected_shots and len(shots) == len(expected_shots), mid)
        shot_map = {r["event_id"]: r for r in shots}
        for r in shots:
            e = by_id[r["event_id"]]
            check("shot_raw_fidelity_and_exposure", json.loads(r["raw_event_json"]) == e and tri(r["in_messi_intervals"]) == inside(e), mid, e["id"])
            value = e.get("shot", {}).get("statsbomb_xg")
            check("shot_xg_fidelity", equal_number(r["xg"], value) and tri(r["xg_valid"]) == numeric_xg(value), mid)
            for v in VIEWS:
                expected = all_true((inside(e), raw_filter(e, v)))
                check("shot_view_filter_and_exposure", tri(r[v + "_eligible"]) == expected and tri(r[v + "_shot_filter_eligible"]) == raw_filter(e, v), mid, e["id"])
                check("shot_exclusion_reason_present", (r[v + "_eligible"] == "True") == (r[v + "_exclusion_reasons"] == ""), mid)
            check("phase_excluded_shot_subset", r[VIEWS[1] + "_eligible"] != "True" or r[VIEWS[0] + "_eligible"] == "True", mid)
        assists = grouped["shot_assisting_passes"][mid]
        expected_passes = {e["id"] for e in events if e["type"]["name"] == "Pass" and e.get("team", {}).get("id") == TEAM_ID
                           and e.get("player", {}).get("id") == MESSI_ID and (e.get("pass", {}).get("assisted_shot_id")
                           or e.get("pass", {}).get("shot_assist") or e.get("pass", {}).get("goal_assist"))}
        for e in events:
            pid = e.get("shot", {}).get("key_pass_id")
            p = by_id.get(pid)
            if p and p.get("team", {}).get("id") == TEAM_ID and p.get("player", {}).get("id") == MESSI_ID:
                expected_passes.add(pid)
        check("all_raw_messi_assist_candidates_retained", {r["pass_id"] for r in assists} == expected_passes and len(assists) == len(expected_passes), mid)
        eligible_attributions = defaultdict(list)
        for r in assists:
            p, s = by_id[r["pass_id"]], by_id.get(r["shot_id"])
            check("assist_pass_raw_fidelity", json.loads(r["pass_raw_json"]) == p and tri(r["pass_in_messi_intervals"]) == inside(p), mid, p["id"])
            valid = tri(r["link_valid"])
            if valid:
                check("assist_explicit_same_match_teammate_link", bool(s) and s["type"]["name"] == "Shot"
                      and s.get("team", {}).get("id") == TEAM_ID and s.get("player", {}).get("id") != MESSI_ID
                      and (p.get("pass", {}).get("assisted_shot_id") == s["id"] or s.get("shot", {}).get("key_pass_id") == p["id"])
                      and p["index"] < s["index"] and p["period"] == s["period"], mid)
                eligible_attributions[s["id"]].append(p["id"])
            if s:
                check("assist_shot_raw_fidelity", json.loads(r["shot_raw_json"]) == s and tri(r["shot_in_messi_intervals"]) == inside(s), mid)
            for v in VIEWS:
                check("assist_filter_same_as_team_shot", not s or s["type"]["name"] != "Shot" or tri(r[v + "_shot_filter_eligible"]) == raw_filter(s, v), mid)
                if valid and s:
                    expected = all_true((inside(p), inside(s), raw_filter(s, v)))
                    if inside(p) != inside(s) and raw_filter(s, v) is not False:
                        expected = None
                    check("assist_view_filter_and_exposure", tri(r[v + "_eligible"]) == expected, mid, p["id"])
                if r[v + "_eligible"] == "True":
                    check("eligible_assist_link_and_team_inclusion", valid and s and s["id"] in shot_map and shot_map[s["id"]][v + "_eligible"] == "True", mid)
            check("phase_excluded_assist_subset", r[VIEWS[1] + "_eligible"] != "True" or r[VIEWS[0] + "_eligible"] == "True", mid)
        check("shots_have_unique_messi_pass_attribution", all(len(x) == 1 for x in eligible_attributions.values()), mid)
        if match:
            for v in VIEWS:
                key = v + "_eligible"
                for label, records, count_name, xg_name in (
                    ("team", shots, "team_shots", "team_xg"),
                    ("messi_own", [r for r in shots if r["shooter_id"] == str(MESSI_ID)], "messi_own_shots", "messi_own_xg"),
                    ("teammates", [r for r in shots if r["shooter_id"] != str(MESSI_ID)], "teammates_shots", "teammates_xg"),
                    ("assists", assists, "messi_shot_assists", "messi_assisted_xg")):
                    true = [r for r in records if tri(r[key]) is True]
                    unknown = any(tri(r[key]) is None for r in records)
                    present_xgs = [float(r["xg"]) for r in true if r["xg"] and numeric_xg(float(r["xg"]))]
                    expected_count = None if unknown else len(true)
                    expected_xg = None if unknown or len(present_xgs) != len(true) else math.fsum(present_xgs)
                    check("match_counts_equal_supporting_records", equal_number(match[v + "_" + count_name], expected_count)
                          and equal_number(match[v + "_" + count_name + "_known"], len(true)), mid, label)
                    check("match_xg_equal_supporting_records", equal_number(match[v + "_" + xg_name], expected_xg)
                          and equal_number(match[v + "_" + xg_name + "_known"], math.fsum(present_xgs)), mid, label)
                for suffix in ("shots", "xg"):
                    keys = [v + "_" + who + "_" + suffix for who in ("team", "messi_own", "teammates")]
                    if all(match[k] != "" for k in keys):
                        check("team_partition_own_plus_teammates", math.isclose(float(match[keys[0]]), float(match[keys[1]]) + float(match[keys[2]]), rel_tol=1e-10, abs_tol=1e-10), mid)
                a, g, n = (match[v + "_messi_" + k] for k in ("shot_assists", "goal_assists", "nongoal_shot_assists"))
                check("assist_goal_nongoal_partition", not a or bool(g and n) and int(a) == int(g) + int(n), mid)
                for suffix in ("team_shots", "team_xg", "messi_own_shots", "messi_own_xg", "teammates_shots", "teammates_xg", "messi_shot_assists", "messi_assisted_xg"):
                    a, b = match[VIEWS[0] + "_" + suffix], match[VIEWS[1] + "_" + suffix]
                    if a and b:
                        check("match_phase_excluded_subset", float(b) <= float(a) + 1e-10, mid, suffix)
        if number % 150 == 0 or number == len(fixtures):
            print(f"Validated {number}/{len(fixtures)} source matches", flush=True)
    observed_audit = defaultdict(set)
    audit_rows = 0
    for r in rows(output / "messi_event_audit.csv"):
        mid = int(r["match_id"])
        check("messi_audit_event_unique", r["event_id"] not in observed_audit[mid], mid)
        observed_audit[mid].add(r["event_id"])
        audit_rows += 1
    check("all_messi_events_audited", dict(observed_audit) == {mid: ids for mid, ids in expected_messi_audit.items() if ids})
    check("messi_audit_row_count", audit_rows == provenance["table_row_counts"]["messi_event_audit"])
    check("source_event_total", event_count == provenance["events_scanned"] == 1973010)
    integrity = list(rows(output / "input_integrity.csv"))
    check("input_integrity_count_and_bytes", len(integrity) == 1073 and sum(int(r["byte_size"]) for r in integrity) == 1706931950)
    zero_ids = [mid for mid, r in matches.items() if r["completed_dribbles"] == "0"]
    zero_expected = {mid for mid, r in fixtures.items() if r["zero_completed_dribbles_in_verified_appearance"] == "True"}
    check("zero_completed_dribble_cohort_retained", set(zero_ids) == zero_expected and len(zero_ids) == 20)
    unresolved = [r for r in issues if r["severity"] == "unresolved"]
    issue_counts = Counter(r["code"] for r in issues)
    unresolved_counts = Counter(r["code"] for r in unresolved)
    warning_matches = {r["match_id"] for r in issues if r["severity"] == "warning"}
    # Every table is both counted and fingerprinted, even auxiliary audit tables.
    for name, expected_count in provenance["table_row_counts"].items():
        check("all_csv_row_counts", sum(1 for _ in rows(output / f"{name}.csv")) == expected_count, details=name)
    result = {"status": "validation_failed" if failures else "complete_with_unresolved_issues" if unresolved else "complete_with_flags" if warning_matches else "complete",
              "source_revision": REVISION, "fixture_count": len(fixtures), "appearance_count": len(matches), "nonappearance_count": len(non),
              "zero_completed_dribble_appearance_count": len(zero_ids), "zero_attempt_appearance_count": sum(r["dribble_attempts"] == "0" for r in matches.values()),
              "events_scanned": event_count, "source_files_verified": len(integrity), "source_bytes": sum(int(r["byte_size"]) for r in integrity),
              "table_row_counts": provenance["table_row_counts"], "checks": dict(sorted(checks.items())), "check_evaluations": sum(checks.values()),
              "error_count": len(failures), "errors": failures, "issue_counts": dict(sorted(issue_counts.items())),
              "warning_match_count": len(warning_matches), "unresolved_issue_count": len(unresolved),
              "warning_event_types": {code: dict(sorted(counts.items())) for code, counts in sorted(warning_types.items())},
              "metric_exposure_clock_flags": metric_clock_flags,
              "fully_reconciled_exposure_count": sum(r["exposure_status"] == "reconciled" for r in matches.values()),
              "unresolved_issue_counts": dict(sorted(unresolved_counts.items())), "unresolved_match_ids": sorted({int(r["match_id"]) for r in unresolved}),
              "zero_completed_dribble_match_ids": sorted(zero_ids)}
    write_json(report / "validation.json", result)
    write_report(report / "validation.md", result, issues, matches)
    write_dictionary(output, report)
    write_json(report / "status.json", {"status": result["status"], "source_revision": REVISION,
               "match_rows": len(matches), "nonappearance_rows": len(non), "unresolved_issues": len(unresolved), "validation_errors": len(failures)})
    return result


def write_report(path, result, issues, matches):
    r = result
    lines = ["# Messi match preparation: validation", "", f"Status: **{r['status']}**. Pinned source revision: `{REVISION}`.", "",
             "This report concerns mechanical data preparation only. No analysis is done here.", "",
             "## Scope and integrity", "", f"- {r['fixture_count']} available Barcelona La Liga fixtures, 2004/2005–2020/2021; {r['appearance_count']} appearance rows and {r['nonappearance_count']} separately audited nonappearances.",
             f"- {r['source_files_verified']:,} source files / {r['source_bytes']:,} bytes rechecked against the acquisition manifest and pinned Git sizes/blob hashes/SHA-256 without downloading or changing raw files.",
             f"- {r['events_scanned']:,} source events scanned. Event UUID uniqueness across matches is checked with a temporary disk-backed SQLite index; within-match IDs, indexes, team/player identities and period ordering are checked directly.",
             f"- All {r['zero_completed_dribble_appearance_count']} zero-completed-dribble appearances retained; {r['zero_attempt_appearance_count']} have no attempts and a missing success rate.",
             "- Only 2014/2015 and 2015/2016 have all 38 Barcelona fixtures. The September 2007 Zaragoza gap remains unavailable. Existing acquisition manifests, reports, scripts and tests retain their original checksums.", "",
             "## Playing time and eligibility", "",
             "Position intervals are converted with their explicit periods, split at observed Half End/Half Start boundaries, and merged before physical entry/exit refinement. Consecutive/overlapping tactical positions do not create off-pitch spells. Exact substitution and Player Off/Player On clocks refine only same-period, same-second lineup endpoints. Unmatched endpoints remain unresolved. Dismissal cards are checked against event transitions.", "",
             "Elapsed participation includes stoppage time and subtracts recorded temporary departures. Each period starts at its own zero, so halftime is never included and full appearances are never forced to 90 minutes. This is elapsed participation, not ball-in-play time; event durations are not summed to estimate ball-in-play time.", "",
             "Event eligibility uses the supplied period and event index between reconciled boundary events. Incoming transition events are excluded and later same-time actions are eligible; exit transitions and later same-time actions are excluded. Half Start/Half End pairs are retained and checked for equal timestamps. Clocks independently audit that ordering. Source timestamp regressions and clock/order disagreements are flagged without resorting events or changing clocks. A later unresolved spell does not invalidate events in an earlier verified interval; events outside verified spells remain unknown when timing is unresolved.", "",
             "Both views require this identical Messi exposure. All non-penalty creation excludes `88 / Penalty`. Non-penalty creation excluding corner/free-kick phases additionally excludes shot types `61 / Corner`, `62 / Free Kick` and shot play patterns `2 / From Corner`, `3 / From Free Kick`. An `87 / Open Play` shot type does not override its phase. All other recorded phase labels remain. These exact shot rules apply to team shots and the shots linked to Messi passes.", "",
             "Explicit forward or reciprocal links identify shots. Conflicting, missing or multiply attributed links stay unresolved; assist flags alone do not create a target. A pass with both flags can count only once. Assisted xG sums the linked shots' StatsBomb xG and is not an independent xA model. Pass/shot phase and exposure disagreements retain both raw annotations.", "",
             "## Validation results", "", f"{r['check_evaluations']:,} persisted-output check evaluations across {len(r['checks'])} check families; **{r['error_count']} errors**. Full counts and errors are in `validation.json`.", "",
             "The validator independently rereads every raw event file and checks support-table completeness, raw-field fidelity, interval clocks/order and exposure sums, dribble counts/rates, pass targets, identical shot filters, count/xG sums, own-shot/teammate partitions (absolute/relative tolerance 1e-10), equal-view subset invariants, source/cohort expectations and output checksums.", "",
             "| Output | Rows |", "| --- | ---: |"]
    lines += [f"| `{name}.csv` | {count:,} |" for name, count in sorted(r["table_row_counts"].items())]
    lines += ["", "## Flags and inspected edge cases", "", "All flag records, including source event IDs and structured details, are in `../../data/processed/issues.csv`. Flags do not remove appearances.", "",
              "| Flag | Records | Example match / event |", "| --- | ---: | --- |"]
    for code, count in r["issue_counts"].items():
        first = next(i for i in issues if i["code"] == code)
        lines.append(f"| `{code}` | {count} | {first['match_id']} / {first['event_id'] or 'lineup/period'} |")
    lines += ["", f"Fully reconciled total exposure: {r['fully_reconciled_exposure_count']}/{r['appearance_count']} appearances. Other rows remain present with verified partial components and missing unresolved totals.", ""]
    for code, counts in r["warning_event_types"].items():
        lines.append(f"- `{code}` affects: " + ", ".join(f"{count} {name}" for name, count in counts.items()) + ".")
    lines += [f"- Clock/exposure disagreements on measured Messi dribbles, shot-assisting passes or Barcelona shots: {len(r['metric_exposure_clock_flags'])}. All affected IDs, if any, are retained in `validation.json`."]
    examples = {
        68353: "Late substitute with consecutive tactical roles: roles merge before exposure calculation.",
        68350: "Halftime exit: first-half stoppage time is retained; the period-2 zero-time exit adds no duration.",
        69288: "Temporary Player Off/Player On followed by an injury substitution: temporary absence is subtracted separately.",
        69299: "Permanent Player Off near the final whistle: participation ends at the event, rather than the final whistle.",
        265830: "Zero-duration halftime tactical position preceding substitution-on is retained in the raw-position audit and adds no exposure.",
        3773477: "Halftime injury substitution with a zero-duration tactical artifact: exact incoming event anchors the positive-duration interval.",
        16029: "Player Off at 18:15.710, Player On at 25:54.905 and an injury substitution at 25:55.024: the 459.195-second off-pitch gap is excluded, while the recorded 0.119-second return is retained despite having no intervening action events. This is elapsed participation at the provider's timestamp precision."}
    lines += [""]
    for mid, description in examples.items():
        if mid in matches:
            value = matches[mid]["messi_elapsed_seconds"] or "unresolved"
            lines.append(f"- Match {mid}: {description} Recorded elapsed participation: {value} seconds.")
    if 70284 in matches:
        m = matches[70284]
        lines += [f"- Match 70284 ({m['match_date']}, {m['home_away']} vs {m['opponent']}): permanent Player Off event `caab1b85-fea4-493a-a15c-512c55ce98ae` at period-2 22:01.681 (match clock 67:01) conflicts with a new tactical position beginning at 78:25 and Tactical Shift event `7f9c9638-219a-4b58-887d-7ae895d6f509`. No Player On or substitution-on reconciles that restart, and no later Messi player actions establish a return. The verified earlier spell and its events remain usable; the disputed spell and total elapsed time remain unresolved. Do not infer whether the permanent-off flag or the later tactical lineup is wrong."]
    lines += ["", "## Unresolved issues", ""]
    if r["unresolved_issue_count"]:
        lines += [f"{r['unresolved_issue_count']} unresolved annotations affect matches {', '.join(map(str, r['unresolved_match_ids']))}. No match is removed. Affected strict aggregate values remain missing where eligibility, target attribution, or xG cannot be verified; `_known` columns retain only verified components.", "",
                  "No replacement values are assumed for these records.", ""]
        for issue in [i for i in issues if i["severity"] == "unresolved"][:30]:
            lines.append(f"- Match {issue['match_id']}, event {issue['event_id'] or 'lineup/period'}: `{issue['code']}` — {issue['detail_json']}")
    else:
        lines.append("No unresolved preparation issues. Recorded source-quality flags remain available for review; no automatic data correction has been made.")
    if r["error_count"]:
        lines += ["", "Validation errors:", "", *[f"- {e}" for e in r["errors"][:30]]]
    lines += ["", "## Reproduce", "", "```sh", "python3 scripts/prepare_messi.py", "python3 scripts/validate_messi_preparation.py", "python3 -m unittest discover -s tests -v", "```", "",
              "The first command hashes the full pinned input set, processes matches individually, writes deterministic CSVs and validates them. The second checks saved outputs against every raw event file and leaves acquisition outputs untouched. Python's standard library is sufficient. `provenance.json` fingerprints inputs, preparation code and tables. Any code change requires regeneration before its code fingerprint validates.", "",
              "Prepared tables remain local under `data/processed/`, covered by `.gitignore`; Source credit: StatsBomb Open Data.", ""]
    atomic_text(path, "\n".join(lines))


def description(field):
    exact = {
        "match_id": ("identifier", "Pinned source match ID; join every event with this match ID."),
        "source_revision": ("Git revision", "Pinned input revision; identical across tables."),
        "season_id": ("identifier", "Source season ID."), "season": ("label", "Source season name, YYYY/YYYY."),
        "match_date": ("date", "Source local fixture date, YYYY-MM-DD."), "home_away": ("label", "Barcelona home/away perspective."),
        "opponent": ("label", "Opponent display name."), "opponent_id": ("identifier", "Source opponent team ID."),
        "messi_elapsed_seconds": ("seconds", "Sum of reconciled per-period participation intervals; includes stoppage time, excludes halftime and recorded off-pitch spells; missing if unresolved."),
        "messi_elapsed_minutes": ("minutes", "Elapsed seconds / 60; not a 90-minute cap or ball-in-play measure."),
        "messi_elapsed_seconds_known": ("seconds", "Sum of verified participation intervals only; potentially partial when total exposure is unresolved."),
        "messi_elapsed_minutes_known": ("minutes", "Verified interval seconds / 60; not a replacement for unresolved total exposure."),
        "dribble_success_rate": ("proportion 0–1", "Complete / attempts; missing with no attempts, unknown outcomes or unresolved dribble eligibility."),
        "recorded_dribble_attempts": ("events", "All recorded Messi Dribble events, before exposure verification; preserves awkward records."),
        "dribble_attempts": ("events", "Messi Dribble events verified inside participation; missing if any recorded attempt cannot be verified. A disputed later spell does not invalidate verified earlier attempts."),
        "completed_dribbles": ("events", "Attempts with outcome 8 / Complete; missing if outcome or dribble eligibility is unresolved."),
        "incomplete_dribbles": ("events", "Attempts with outcome 9 / Incomplete; missing if outcome or dribble eligibility is unresolved."),
        "unknown_dribble_outcomes": ("events", "Recorded attempts lacking a recognized, matching outcome ID/name."),
        "quality_flags": ("semicolon-separated codes", "Source-quality flags and unresolved issues for the match; empty means none."),
        "unresolved_issue_count": ("records", "Number of unresolved issue records for this match; review issues.csv."),
        "exposure_status": ("label", "reconciled / unresolved; nonappearances are separate."),
        "participation_status": ("label", "appeared / did_not_play / ambiguous, from independent acquisition-compatible evidence."),
        "xg": ("expected goals", "Unmodified shot.statsbomb_xg; missing or invalid values cannot establish a verified zero sum."),
        "xg_valid": ("boolean", "Finite numeric StatsBomb xG in [0,1]."),
        "complete": ("nullable boolean", "True for Complete, False for Incomplete; missing if outcome unverified."),
        "outcome_verified": ("boolean", "Dribble outcome matches recognized ID/name pair."),
        "link_valid": ("boolean", "Explicit same-match pass/shot link resolves without conflicting target, team, shooter, period, order or multiple attribution."),
        "link_mode": ("label", "reciprocal / pass_assisted_shot_id / shot_key_pass_id / flags_only."),
        "link_issues": ("semicolon-separated codes", "Unresolved link problems; see issues.csv."),
        "in_messi_intervals": ("nullable boolean", "Eligibility by period/index within reconciled Messi participation."),
        "pass_in_messi_intervals": ("nullable boolean", "Pass exposure eligibility; both pass and shot must qualify."),
        "shot_in_messi_intervals": ("nullable boolean", "Linked shot exposure eligibility; both pass and shot must qualify."),
        "clock_in_messi_intervals": ("boolean", "Independent inclusive clock-range audit, not the event-order eligibility decision."),
        "clock_order_disagreement": ("boolean", "Clock-range membership differs from period/index membership."),
        "is_on_pitch_action": ("boolean", "Excludes administrative discipline/injury/substitution/Player On/Off when auditing positive playing evidence."),
        "start_index": ("event-index boundary", "Inclusive index: first Half Start, or physical incoming event index + 1."),
        "end_index_exclusive": ("event-index boundary", "Exclusive index: physical outgoing event index, or last Half End index + 1."),
        "coarse_start_ms": ("milliseconds", "Unrefined position-union start clock; source position times have second resolution; period splits use exact period boundaries."),
        "coarse_end_ms": ("milliseconds", "Unrefined position-union end clock; retained even when physical boundary refinement is unresolved."),
        "elapsed_seconds": ("seconds", "Interval end minus start within one period; missing for unresolved intervals."),
        "duration_seconds": ("seconds", "Observed Half End minus Half Start for this period."),
        "position_rows_json": ("JSON integer array", "1-based raw position rows merged into this per-period participation interval."),
        "status": ("label", "reconciled or unresolved timing."),
        "boundary_status": ("label", "Whether paired period boundary annotations agree."),
        "event_id": ("UUID", "Unmodified source event UUID."),
        "pass_id": ("UUID", "Source pass event UUID; join with match_id."),
        "shot_id": ("UUID", "Resolved source shot UUID, otherwise missing; target_ids_json preserves explicit supplied candidates."),
        "shooter_id": ("identifier", "Source shot player ID; Messi=5503."),
        "shot_goal": ("nullable boolean", "Linked shot outcome is Goal; partitions eligible direct assists without double counting flags."),
        "is_messi_own_shot": ("boolean", "Source shooter is Messi, retained to verify the team partition."),
        "shot_type_id": ("identifier", "Source shot.type.id; 61 Corner, 62 Free Kick, 87 Open Play, 88 Penalty."),
        "shot_type": ("label", "Unmodified shot.type.name; distinct from the possession play pattern."),
        "play_pattern_id": ("identifier", "Source play_pattern.id; 2 From Corner, 3 From Free Kick."),
        "play_pattern": ("label", "Unmodified event play_pattern.name; other restart phases are retained."),
        "shot_outcome": ("label", "Unmodified shot.outcome.name."),
        "outcome_id": ("identifier", "Source dribble.outcome.id; 8 Complete, 9 Incomplete."),
        "outcome": ("label", "Source dribble.outcome.name."),
        "pass_shot_assist_json": ("JSON scalar or absent", "True-only optional raw pass.shot_assist; absent, null and false are distinct."),
        "pass_goal_assist_json": ("JSON scalar or absent", "True-only optional raw pass.goal_assist; absent, null and false are distinct."),
        "pass_assisted_shot_id": ("UUID", "Unmodified forward pass.assisted_shot_id, if supplied."),
        "shot_key_pass_id": ("UUID", "Unmodified reciprocal shot.key_pass_id, if supplied."),
        "target_ids_json": ("JSON UUID array", "All explicit shot targets claimed by either link direction; never guessed from timestamps."),
        "severity": ("label", "info / warning / unresolved. Warnings preserve verified event-order results; unresolved strict quantities remain missing where affected."),
        "code": ("label", "Stable machine-readable quality flag."),
        "detail_json": ("JSON object", "Flag evidence and source identifiers."),
        "lineup_member": ("boolean", "Named on team sheet; alone does not prove participation."),
        "player_event_count": ("events", "All source Messi player events, including administrative events."),
        "position_interval_count": ("records", "Raw source playing-position objects; tactical changes may add records."),
        "playing_interval_count": ("records", "Merged, period-specific active participation intervals."),
        "position_row": ("1-based row", "Position object number in the raw Messi lineup positions list."),
        "interval_number": ("1-based row", "Merged participation interval number within match."),
        "repository_path": ("path", "Pinned source repository-relative file path."),
        "local_path": ("path", "Project-relative raw input file path."),
        "byte_size": ("bytes", "Rechecked unchanged source file size."),
        "sha256": ("hex digest", "Recomputed source SHA-256."),
        "git_blob_sha1": ("hex digest", "Recomputed Git blob hash, checked against pinned inventory."),
        "verified": ("boolean", "Source size, SHA-256 and Git blob hash match pinned/acquisition evidence."),
        "home_score": ("goals", "Source final home score, retained as context without reconstruction."),
        "away_score": ("goals", "Source final away score, retained as context without reconstruction."),
        "kick_off": ("source clock", "Unmodified match kick-off field; no timezone inferred."),
        "match_week": ("source round", "Unmodified source match_week; context only."),
        "possession": ("identifier", "Source within-match possession number; no causal sequence inferred."),
        "event_type": ("label", "Unmodified source event type name."),
    }
    if field in exact:
        return exact[field]
    for view in VIEWS:
        if field.startswith(view + "_"):
            tail = field[len(view) + 1:]
            if tail == "shot_filter_eligible":
                return "nullable boolean", "Shot qualifies under this view's type/phase filter, before Messi exposure or link checks."
            if tail == "eligible":
                return "nullable boolean", "Combined view filter, exposure and (for assists) verified explicit link; blank is unresolved."
            if tail == "exclusion_reasons":
                return "semicolon-separated codes", "All applicable exclusion/unresolved reasons; empty only when eligible."
            known = tail.endswith("_known")
            metric = tail[:-6] if known else tail
            suffix = " Verified components only; never treat this partial value as a complete aggregate." if known else " Missing if any potentially eligible component is unresolved."
            if "xg" in metric and not metric.endswith("count"):
                return "expected goals", "Sum of eligible linked-shot StatsBomb xG (assisted_xg) or eligible team/own/teammate shot xG." + suffix
            if metric.endswith(("shots", "shot_assists", "goal_assists")):
                return "events", "Count of eligible shots or unique direct Messi shot-assisting passes; goal/non-goal partition uses linked shot outcome." + suffix
            return "records", "Count of unresolved eligibility or missing/invalid xG components under this view."
    if field.endswith("_raw_json") or field.startswith("raw_") or field.endswith("_events_json") or field in ("messi_lineup_json", "participation_evidence_json", "pass_type_json", "shot_type_json"):
        return "JSON", "Relevant source object(s), preserved without field deletion; absent/null/false/zero remain distinguishable inside JSON."
    if field.endswith("_timestamp") or field == "timestamp":
        return "HH:MM:SS.sss", "Unmodified period-relative source timestamp."
    if field.endswith("_ms"):
        return "milliseconds", "Exact integer period-relative clock; blank if boundary unresolved."
    if field.endswith("seconds"):
        return "seconds", "Period-relative timestamp converted exactly from source milliseconds."
    if field in ("minute", "second"):
        return "source match clock", "Unmodified source clock component; never subtract across halves to derive exposure."
    if field.endswith("period") or field == "period":
        return "period number", "Source period; 1 first half, 2 second half. Periods 3/4 are supported but not observed in this La Liga scope."
    if field.endswith("_index"):
        return "event index", "Unmodified source within-match event ordering index."
    if field.endswith("_id"):
        return "identifier", "Unmodified source identifier; join within match_id."
    if field.endswith("play_pattern"):
        return "label", "Unmodified pass/shot play_pattern.name; pass and shot phases retained separately."
    if field.endswith("name"):
        return "label", "Unmodified source display name."
    raise ValueError(f"Undocumented prepared field: {field}")


def write_dictionary(output, report):
    schema = {}
    for path in sorted(output.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            fields = next(csv.reader(stream))
        schema[path.name] = {field: {"unit": description(field)[0], "meaning": description(field)[1]} for field in fields}
    write_json(report / "derived-schema.json", schema)
    lines = ["# Prepared-data dictionary", "", f"Source: StatsBomb Open Data, pinned revision `{REVISION}`. CSVs: `../../data/processed/`. Standard UTF-8 CSV; one header, deterministic source/date/index ordering, no pandas dependency.", "",
             "## Missing values and units", "",
             "CSV empty cells are missing, unresolved or not applicable, according to the column definition. They are never automatically zero. `True`/`False` are booleans; a blank nullable boolean is unresolved. JSON columns preserve absent keys, explicit null, false and numeric zero. Assist flag scalar columns use the literal `absent` for omitted keys. A verified empty event set yields a count of 0 and xG sum of 0.0; a success rate with zero attempts is blank. Unknown dribble outcomes do not become failures. Missing/invalid eligible shot xG or unresolved potentially eligible links produce missing strict aggregates. `_known` columns are explicitly partial verified components, not complete replacements.", "",
             "Counts are events or records. Success rate is a proportion, not a percentage. xG/assisted xG use the provider's expected-goals units. Millisecond boundaries remain integers; seconds preserve milliseconds and minutes equal seconds/60. No per-90 normalization or ball-in-play exposure is supplied.", "",
             "## Creation views", "",
             "- `all_nonpenalty`: exclude shot type ID 88 / Penalty.",
             "- `nonpenalty_excl_corner_freekick`: exclude penalties, direct shot type IDs 61 / Corner or 62 / Free Kick, and play pattern IDs 2 / From Corner or 3 / From Free Kick. Keep Regular Play, From Throw In, From Counter, From Goal Kick, Other, From Keeper and From Kick Off. `Open Play` shot type alone is insufficient.", "",
             "Both views use identical reconciled Messi exposure and the same shot eligibility for team output and linked assisted shots. Counts of direct passes include goal and non-goal shot assists once per pass. Assisted xG is calculated from the linked shots, not a separately supplied xA model. Team output partitions into Messi's own and teammates' shots/xG. Dribbling and exposure are common columns shared by both views.", "",
             "Playing intervals merge touching/overlapping tactical positions per period and use exact matching physical transition events for entry/exit. Eligibility uses period/index between boundary events; timestamps are independently audited. Incoming event itself is excluded; outgoing event and later actions are excluded. Paired Half Start/Half End clocks establish complete periods including stoppage time. Temporary Player Off/Player On gaps are subtracted. Unresolved boundaries are flagged, never resolved by forcing 90 minutes or adding invented data.", "",
             "## Files and join keys", "",
             "`matches.csv`: one row per verified appearance. `nonappearances.csv`: separate fixture audit with no analytical zero rows. `match_context.csv`: all fixtures' supplied context. Every event UUID joins with `match_id`; positions use `(match_id, position_row)` and playing intervals `(match_id, interval_number)`. `barcelona_shots.csv` includes ALL Barcelona shots in all 524 fixtures, including excluded shots. `shot_assisting_passes.csv` includes ALL explicit/flagged Messi candidate passes, including excluded/unresolved candidates. `link_audit.csv` audits candidate links for both teams. `messi_event_audit.csv` audits every Messi player event against participation. `input_integrity.csv` and `provenance.json` retain reproducibility evidence; `issues.csv` retains flags.", "",
             "## Column reference", "", "The machine-readable counterpart, `derived-schema.json`, covers every CSV column. Common field descriptions are repeated below for direct lookup.", ""]
    for table, fields in schema.items():
        lines += [f"### {table}", "", "| Column | Unit/type | Meaning |", "| --- | --- | --- |"]
        for field, entry in fields.items():
            lines.append(f"| `{field}` | {entry['unit']} | {entry['meaning']} |")
        lines += [""]
    atomic_text(report / "derived-data-dictionary.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        result = validate(args.project_root.resolve())
        print(json.dumps({k: result[k] for k in ("status", "appearance_count", "nonappearance_count", "error_count", "unresolved_issue_count")}, indent=2))
        return 0 if result["error_count"] == 0 else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
