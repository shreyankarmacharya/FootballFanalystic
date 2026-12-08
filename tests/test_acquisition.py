"""Focused failure/recovery and participation tests; no live network or raw data."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_statsbomb as download
from verify_statsbomb import participation


class Response(io.BytesIO):
    def __init__(self, content):
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content))}


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="statsbomb-acquisition-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = argparse.Namespace(project_root=self.root, workers=2, retries=3, timeout=1, file_timeout=5, offline=False)
        self.repository_path = "data/events/1.json"
        self.payload = json.dumps([{"id": "event-1", "index": 1, "type": {"id": 30, "name": "Pass"},
                                    "period": 1, "timestamp": "00:00:01.000", "pass": {}}]).encode()
        self.tree = {self.repository_path: {"size": len(self.payload), "sha": hashlib.sha1(
            f"blob {len(self.payload)}\0".encode() + self.payload).hexdigest()}}

    def downloader(self):
        return download.Downloader(self.args, self.tree)

    def test_transient_error_retries_then_atomic_success_and_verified_resume(self):
        downloader = self.downloader()
        with patch.object(download, "request", side_effect=[urllib.error.URLError("temporary"), Response(self.payload)]) as request, \
                patch.object(downloader.stop_requested, "wait", return_value=False):
            downloader.ensure([self.repository_path])
        self.assertEqual(request.call_count, 2)
        target = downloader.raw / self.repository_path
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertFalse(target.with_name(target.name + ".part").exists())
        with patch.object(download, "request", side_effect=AssertionError("resume must use verified cache")):
            self.downloader().ensure([self.repository_path])
        with (self.root / "manifests/download-manifest.csv").open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["download_status"], "verified_cached")
        self.assertEqual(row["integrity_status"], "pinned_git_tree_verified")

    def test_permanent_transfer_failure_keeps_existing_file_and_records_failure(self):
        downloader = self.downloader()
        target = downloader.raw / self.repository_path
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing invalid cache")
        with patch.object(download, "request", side_effect=urllib.error.URLError("offline")) as request, \
                patch.object(downloader.stop_requested, "wait", return_value=False):
            with self.assertRaises(RuntimeError):
                downloader.ensure([self.repository_path])
        self.assertEqual(request.call_count, 3)
        self.assertEqual(target.read_bytes(), b"existing invalid cache")
        self.assertEqual(downloader.rows[self.repository_path]["validation_status"], "failed")
        self.assertFalse(target.with_name(target.name + ".part").exists())

    def test_valid_json_corruption_is_detected_and_replaced(self):
        downloader = self.downloader()
        with patch.object(download, "request", return_value=Response(self.payload)):
            downloader.ensure([self.repository_path])
        target = downloader.raw / self.repository_path
        target.write_bytes(self.payload.replace(b"event-1", b"event-2"))
        with patch.object(download, "request", return_value=Response(self.payload)) as request:
            self.downloader().ensure([self.repository_path])
        self.assertEqual(request.call_count, 1)
        self.assertEqual(target.read_bytes(), self.payload)

    def test_offline_missing_file_fails_without_network(self):
        self.args.offline = True
        with patch.object(download, "request", side_effect=AssertionError("offline must not fetch")):
            with self.assertRaises(RuntimeError):
                self.downloader().ensure([self.repository_path])

    def test_top_level_shape_rejected_and_optional_pass_fields_preserved(self):
        target = self.root / "example.json"
        target.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            download.validate_file(target, self.repository_path)
        target.write_bytes(self.payload)
        self.assertEqual(download.validate_file(target, self.repository_path), "valid_json_expected_shape")
        self.assertEqual(target.read_bytes(), self.payload)

    def test_duplicate_fixture_identity_is_rejected_even_with_different_ids(self):
        target = self.root / "data/matches/11/37.json"
        target.parent.mkdir(parents=True)
        match = {"match_id": 1, "match_date": "2005-01-01", "home_team": {"home_team_id": 217}, "away_team": {"away_team_id": 1}}
        target.write_text(json.dumps([match, {**match, "match_id": 2}]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            download.select_fixtures(self.root, [{"season_id": 37}])


class ParticipationTests(unittest.TestCase):
    def player(self, positions):
        return [{"team_id": 217, "lineup": [{"player_id": 5503, "positions": positions, "cards": []}]}]

    def interval(self):
        return {"position_id": 17, "from": "60:00", "to": None, "from_period": 2, "to_period": None,
                "start_reason": "Substitution - On (Tactical)", "end_reason": "Final Whistle"}

    def event(self, kind, **kwargs):
        return {"id": "e1", "type": {"name": kind}, "team": {"id": 217}, **kwargs}

    def test_unused_substitute_and_bench_card_do_not_prove_appearance(self):
        bench_card = self.event("Bad Behaviour", player={"id": 5503}, bad_behaviour={"card": {"name": "Yellow Card"}})
        result = participation(self.player([]), [bench_card])
        self.assertEqual(result["messi_participation_status"], "did_not_play")
        self.assertEqual(result["messi_completed_dribbles"], "")

    def test_substitute_with_intervals_and_no_dribbles_is_zero_dribble_appearance(self):
        substitution = self.event("Substitution", player={"id": 1}, substitution={"replacement": {"id": 5503}})
        result = participation(self.player([self.interval()]), [substitution])
        self.assertEqual(result["messi_participation_status"], "appeared")
        self.assertTrue(result["zero_completed_dribbles_in_verified_appearance"])

    def test_conflicting_or_malformed_interval_evidence_is_ambiguous(self):
        action = self.event("Pass", player={"id": 5503})
        self.assertEqual(participation(self.player([]), [action])["messi_participation_status"], "ambiguous")
        self.assertEqual(participation(self.player([{**self.interval(), "from": "bad"}]), [action])["messi_participation_status"], "ambiguous")


if __name__ == "__main__":
    unittest.main()
