"""Targeted timing/link/filter cases, including counterexamples to naive rules."""
from contextlib import closing
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
import sqlite3
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from messi_preparation import (VIEWS, Issues, clock_ms, exposure, build_links, period_bounds,
                               reconcile_intervals, shot_filter)
from prepare_messi import sum_eligible, Tables, prepare_match


def event(name, index, period=1, clock="00:00:00.000", player=None, **extra):
    e = {"id": f"event-{index}", "index": index, "period": period, "timestamp": clock,
         "type": {"name": name}, "team": {"id": 217}, **extra}
    if player is not None:
        e["player"] = {"id": player}
    return e


def position(start="00:00", end=None, fp=1, tp=None, start_reason="Starting XI", end_reason="Final Whistle"):
    return {"from": start, "to": end, "from_period": fp, "to_period": tp,
            "start_reason": start_reason, "end_reason": end_reason, "position_id": 17, "position": "Right Wing"}


def periods():
    # 47-minute first half, 49-minute second half, with an excluded halftime.
    return [event("Half Start", 1), event("Half End", 10, clock="00:47:00.250"),
            event("Half Start", 11, 2), event("Half End", 30, 2, "00:49:00.750")]


class TimingTests(unittest.TestCase):
    def reconcile(self, positions, events):
        issues = Issues()
        events = sorted(events, key=lambda e: e["index"])
        intervals = reconcile_intervals(positions, events, period_bounds(events, 1, issues), 1, issues)
        return intervals, issues.rows

    def test_milliseconds_and_period_specific_full_appearance(self):
        self.assertEqual(clock_ms("81:19"), 4879000)
        self.assertEqual(clock_ms("00:36:19.428"), 2179428)
        ints, issues = self.reconcile([position()], periods())
        self.assertEqual(sum(i.end_ms - i.start_ms for i in ints), 5761000)
        self.assertEqual([i.period for i in ints], [1, 2])
        self.assertFalse(issues)

    def test_halftime_exit_retains_first_half_stoppage(self):
        events = periods() + [event("Substitution", 12, 2, player=5503, substitution={"replacement": {"id": 2}})]
        ints, issues = self.reconcile([position(end="45:00", tp=2, end_reason="Substitution - Off (Tactical)")], events)
        self.assertEqual(len(ints), 1)
        self.assertEqual(ints[0].end_ms, 2820250)
        self.assertFalse(any(i["severity"] == "unresolved" for i in issues))
        self.assertIs(exposure(event("Shot", 9, clock="00:46:59.000"), ints, True)[0], True)
        self.assertIs(exposure(event("Shot", 13, 2), ints, True)[0], False)

    def test_tactical_roles_merge_and_use_exact_incoming_clock(self):
        events = periods() + [event("Substitution", 20, 2, "00:36:19.428", player=4, substitution={"replacement": {"id": 5503}})]
        pos = [position("81:19", "81:38", 2, 2, "Substitution - On (Tactical)", "Tactical Shift"),
               position("81:38", fp=2, start_reason="Tactical Shift")]
        ints, issues = self.reconcile(pos, events)
        self.assertEqual(len(ints), 1)
        self.assertEqual(ints[0].start_ms, 2179428)
        self.assertEqual(ints[0].end_ms - ints[0].start_ms, 761322)
        self.assertFalse(issues)

    def test_temporary_departure_and_same_time_order(self):
        events = periods() + [event("Player Off", 5, clock="00:20:00.700", player=5503),
                              event("Player On", 7, clock="00:21:00.800", player=5503)]
        pos = [position(end="20:00", tp=1, end_reason="Player Off"),
               position("21:00", fp=1, start_reason="Player On")]
        ints, _ = self.reconcile(pos, events)
        self.assertEqual(sum(i.end_ms - i.start_ms for i in ints), 5761000 - 60100)
        self.assertIs(exposure(event("Shot", 4, clock="00:20:00.700"), ints, True)[0], True)
        self.assertIs(exposure(event("Shot", 6, clock="00:20:00.700"), ints, True)[0], False)
        self.assertIs(exposure(event("Shot", 6, clock="00:21:00.800"), ints, True)[0], False)
        self.assertIs(exposure(event("Shot", 8, clock="00:21:00.800"), ints, True)[0], True)

    def test_unmatched_endpoint_is_missing_not_an_assumed_exit(self):
        ints, issues = self.reconcile([position(end="30:00", tp=1, end_reason="Substitution - Off (Injury)")], periods())
        self.assertEqual(ints[0].status, "unresolved")
        self.assertIsNone(ints[0].end_ms)
        self.assertIsNone(exposure(event("Shot", 4, clock="00:15:00.000"), ints, True)[0])
        self.assertIn("participation_boundary_unresolved", [i["code"] for i in issues])

    def test_return_immediately_before_substitution_keeps_positive_elapsed_time(self):
        events = periods() + [event("Player On", 5, clock="00:25:54.905", player=5503),
                              event("Substitution", 6, clock="00:25:55.024", player=5503, substitution={"replacement": {"id": 9}})]
        ints, issues = self.reconcile([position("25:54", "25:55", 1, 1, "Player On", "Substitution - Off (Injury)")], events)
        self.assertEqual(ints[0].end_ms - ints[0].start_ms, 119)
        self.assertEqual(ints[0].start_index, ints[0].end_index_exclusive)
        self.assertFalse(issues)

    def test_zero_halftime_role_is_audit_only_and_overlap_is_union(self):
        events = periods() + [event("Substitution", 12, 2, player=4, substitution={"replacement": {"id": 5503}})]
        pos = [position("45:00", "45:00", 2, 2, "Tactical Shift", "Substitution - On (Tactical)"),
               position("45:00", fp=2, start_reason="Substitution - On (Tactical)"),
               position("60:00", fp=2, start_reason="Tactical Shift")]
        ints, issues = self.reconcile(pos, events)
        self.assertEqual(len(ints), 1)
        self.assertEqual(ints[0].start_index, 13)
        self.assertEqual(ints[0].end_ms - ints[0].start_ms, 2940750)
        self.assertIn("zero_duration_position_records", [i["code"] for i in issues])
        self.assertIn("overlapping_positions_merged", [i["code"] for i in issues])

    def test_dismissal_ends_interval_and_disagreeing_period_ends_flag(self):
        events = periods() + [event("Bad Behaviour", 5, clock="00:30:00.123", player=5503,
                                   bad_behaviour={"card": {"id": 5, "name": "Red Card"}})]
        ints, issues = self.reconcile([position(end="30:00", tp=1, end_reason="Red Card")], events)
        self.assertEqual(ints[0].end_ms, 1800123)
        self.assertIs(exposure(event("Shot", 6, clock="00:30:00.123"), ints, True)[0], False)
        self.assertFalse(issues)
        recorder = Issues()
        period_bounds(periods() + [event("Half End", 9, clock="00:46:59.000")], 1, recorder)
        self.assertIn("period_boundary_unresolved", [i["code"] for i in recorder.rows])

    def test_permanent_exit_then_tactical_reentry_preserves_verified_prefix(self):
        events = periods() + [event("Player Off", 20, 2, "00:22:01.681", player=5503, player_off={"permanent": True}),
                              event("Tactical Shift", 25, 2, "00:33:25.711", tactics={"lineup": [{"player": {"id": 5503}}]})]
        pos = [position(end="67:01", tp=2, end_reason="Player Off (Permanent)"),
               position("78:25", fp=2, start_reason="Tactical Shift")]
        ints, issues = self.reconcile(pos, events)
        self.assertIn("permanent_exit_tactical_lineup_conflict", [i["code"] for i in issues])
        self.assertIs(exposure(event("Dribble", 15, 2, "00:10:00.000"), ints, True, False)[0], True)
        self.assertIsNone(exposure(event("Shot", 26, 2, "00:35:00.000"), ints, True, False)[0])


class OrchestrationTests(unittest.TestCase):
    def run_match(self, actions, positions=None):
        initial = [event("Starting XI", 1, tactics={"lineup": [{"player": {"id": 5503}}]}),
                   event("Half Start", 2), event("Half Start", 3), event("Half End", 50, clock="00:47:00.000"),
                   event("Half End", 51, clock="00:47:00.000"), event("Half Start", 52, 2),
                   event("Half Start", 53, 2), event("Half End", 99, 2, "00:48:00.000"), event("Half End", 100, 2, "00:48:00.000")]
        initial[2]["team"]["id"] = 218
        actions = list(actions)
        source = sorted(initial + actions, key=lambda e: e["index"])
        mapping = {e["id"]: str(uuid.uuid5(uuid.NAMESPACE_DNS, e["id"])) for e in source}
        for e in source:
            e["id"] = mapping[e["id"]]
            if e.get("pass", {}).get("assisted_shot_id"):
                e["pass"]["assisted_shot_id"] = mapping[e["pass"]["assisted_shot_id"]]
            if e.get("shot", {}).get("key_pass_id"):
                e["shot"]["key_pass_id"] = mapping[e["shot"]["key_pass_id"]]
        match = {"match_id": 1, "match_date": "2010-01-01", "season": {"season_id": 42, "season_name": "2009/2010"},
                 "home_team": {"home_team_id": 217, "home_team_name": "Barcelona"},
                 "away_team": {"away_team_id": 218, "away_team_name": "Opponent"}}
        lineups = [{"team_id": 217, "lineup": [{"player_id": 5503, "positions": positions or [position()], "cards": []},
                                                {"player_id": 9, "positions": [], "cards": []}]},
                   {"team_id": 218, "lineup": []}]
        dr = [e for e in source if e["type"]["name"] == "Dribble"]
        previous = {"messi_participation_status": "appeared", "messi_dribble_attempts": str(len(dr)),
                    "messi_completed_dribbles": str(sum(e.get("dribble", {}).get("outcome", {}).get("name") == "Complete" for e in dr))}
        with (
            tempfile.TemporaryDirectory() as directory,
            closing(sqlite3.connect(":memory:")) as database,
            database,
        ):
            database.execute("CREATE TABLE events (event_id BLOB PRIMARY KEY, match_id INTEGER)")
            tables, issues = Tables(Path(directory)), Issues()
            try:
                result, _, _ = prepare_match(match, source, lineups, previous, tables, issues, database)
            finally:
                tables.close()
            return result, issues.rows

    def test_true_zero_attempts_and_missing_outcome_are_distinct(self):
        row, _ = self.run_match([])
        self.assertEqual(row["dribble_attempts"], 0)
        self.assertEqual(row["completed_dribbles"], 0)
        self.assertIsNone(row["dribble_success_rate"])
        row, issues = self.run_match([event("Dribble", 10, clock="00:20:00.000", player=5503, dribble={})])
        self.assertEqual(row["dribble_attempts"], 1)
        self.assertEqual(row["unknown_dribble_outcomes"], 1)
        self.assertIsNone(row["completed_dribbles"])
        self.assertIsNone(row["incomplete_dribbles"])
        self.assertIsNone(row["dribble_success_rate"])
        self.assertIn("dribble_outcome_unknown_or_inconsistent", [i["code"] for i in issues])

    def test_pass_before_exit_and_shot_after_exit_cannot_be_verified_zero(self):
        actions = [event("Pass", 10, clock="00:29:59.000", player=5503, play_pattern={"id": 1, "name": "Regular Play"},
                         **{"pass": {"assisted_shot_id": "event-12", "shot_assist": True}}),
                   event("Substitution", 11, clock="00:30:00.000", player=5503, substitution={"replacement": {"id": 9}}),
                   event("Shot", 12, clock="00:30:01.000", player=9, play_pattern={"id": 1, "name": "Regular Play"},
                         shot={"type": {"id": 87, "name": "Open Play"}, "statsbomb_xg": .2,
                               "outcome": {"name": "Saved"}, "key_pass_id": "event-10"})]
        row, issues = self.run_match(actions, [position(end="30:00", tp=1, end_reason="Substitution - Off (Tactical)")])
        for view in VIEWS:
            self.assertIsNone(row[view + "_messi_shot_assists"])
            self.assertIsNone(row[view + "_messi_assisted_xg"])
        self.assertIn("assist_exposure_boundary_mismatch", [i["code"] for i in issues])


class ViewTests(unittest.TestCase):
    def shot(self, typ=87, name="Open Play", phase=1, phase_name="Regular Play"):
        return event("Shot", 3, shot={"type": {"id": typ, "name": name}, "statsbomb_xg": .2},
                     play_pattern={"id": phase, "name": phase_name})

    def test_open_play_shot_in_corner_phase_is_excluded_in_phase_view(self):
        result = shot_filter(self.shot(phase=2, phase_name="From Corner"))
        self.assertIs(result[VIEWS[0]][0], True)
        self.assertIs(result[VIEWS[1]][0], False)

    def test_direct_setpiece_excluded_even_with_inconsistent_regular_phase(self):
        for typ, name in ((61, "Corner"), (62, "Free Kick")):
            result = shot_filter(self.shot(typ, name))
            self.assertIs(result[VIEWS[0]][0], True)
            self.assertIs(result[VIEWS[1]][0], False)

    def test_penalties_excluded_in_both_and_other_restarts_remain(self):
        self.assertTrue(all(not v[0] for v in shot_filter(self.shot(88, "Penalty")).values()))
        for phase, name in ((4, "From Throw In"), (7, "From Goal Kick"), (8, "From Keeper"), (9, "From Kick Off"), (5, "Other")):
            self.assertTrue(all(v[0] for v in shot_filter(self.shot(phase=phase, phase_name=name)).values()))

    def test_unknown_fields_and_missing_xg_do_not_become_zero(self):
        e = self.shot()
        del e["play_pattern"]
        self.assertIs(shot_filter(e)[VIEWS[0]][0], True)
        self.assertIsNone(shot_filter(e)[VIEWS[1]][0])
        self.assertIsNone(sum_eligible([{"ok": True, "xg": None}], "ok")["xg"])
        self.assertIsNone(sum_eligible([{"ok": None, "xg": .2}], "ok")["count"])
        self.assertEqual(sum_eligible([], "ok")["xg"], 0)


class LinkTests(unittest.TestCase):
    def pair(self, forward=True, reverse=True, flags=None):
        payload = {"assisted_shot_id": "event-3"} if forward else {}
        payload.update(flags if flags is not None else {"goal_assist": True})
        p = event("Pass", 2, clock="00:00:10.000", player=5503, **{"pass": payload})
        shot = {"statsbomb_xg": .3, "outcome": {"name": "Goal"}}
        if reverse:
            shot["key_pass_id"] = p["id"]
        s = event("Shot", 3, clock="00:00:11.000", player=9, shot=shot)
        return p, s

    def test_union_of_goal_and_shot_flags_counts_pass_once(self):
        p, s = self.pair(flags={"goal_assist": True, "shot_assist": True})
        issues = Issues()
        audit, candidates = build_links([p, s], 1, issues)
        self.assertEqual(len(candidates), 1)
        self.assertTrue(candidates[0]["link_valid"])
        self.assertIn("both_assist_flags_single_pass", [r["code"] for r in issues.rows])

    def test_single_explicit_direction_is_sufficient(self):
        for forward, reverse in ((False, True), (True, False)):
            p, s = self.pair(forward, reverse)
            _, candidates = build_links([p, s], 1, Issues())
            self.assertTrue(candidates[0]["link_valid"])

    def test_missing_link_flags_never_invent_shot_target(self):
        p, s = self.pair(False, False)
        _, candidates = build_links([p, s], 1, Issues())
        self.assertFalse(candidates[0]["link_valid"])
        self.assertIsNone(candidates[0]["shot_id"])

    def test_conflicting_reciprocal_links_are_unresolved(self):
        p, s = self.pair()
        s["shot"]["key_pass_id"] = "other-pass"
        _, candidates = build_links([p, s], 1, Issues())
        self.assertFalse(candidates[0]["link_valid"])

    def test_wrong_team_self_shot_and_duplicate_attribution_rejected(self):
        for change in ("wrong_team", "self_shot", "duplicate_pass"):
            p, s = self.pair()
            events = [p, s]
            if change == "wrong_team":
                s["team"]["id"] = 999
            elif change == "self_shot":
                s["player"]["id"] = 5503
            else:
                other = event("Pass", 1, player=4, **{"pass": {"assisted_shot_id": s["id"]}})
                events.insert(0, other)
            _, candidates = build_links(events, 1, Issues())
            self.assertFalse(candidates[0]["link_valid"])


if __name__ == "__main__":
    unittest.main()
