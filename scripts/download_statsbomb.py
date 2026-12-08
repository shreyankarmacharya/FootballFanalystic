#!/usr/bin/env python3
"""Download only the pinned Messi-era Barcelona La Liga sample; stdlib only."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REVISION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
REPOSITORY = "hudl/open-data"
RAW_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1"
TEAM_ID = 217
MESSI_ID = 5503
DOCS = [
    "README.md", "LICENSE.pdf",
    "doc/Open Data Competitions v2.0.0.pdf",
    "doc/Open Data Matches v3.0.0.pdf",
    "doc/Open Data Events v4.0.0.pdf",
    "doc/Open Data Lineups v2.0.0.pdf",
    "doc/StatsBomb Open Data Specification v1.1.pdf",
]
MANIFEST_FIELDS = [
    "source_revision", "repository_path", "source_url", "local_path", "byte_size",
    "sha256", "git_blob_sha1", "expected_byte_size", "expected_git_blob_sha1",
    "download_status", "validation_status", "integrity_status", "attempts",
    "downloaded_at_utc", "verified_at_utc", "error",
]
TLS_CONTEXT = ssl.create_default_context()
# python.org macOS installs may omit their own CA bundle; use trusted OS roots.
if ssl.get_default_verify_paths().cafile is None and not os.environ.get("SSL_CERT_FILE"):
    for system_bundle in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if Path(system_bundle).is_file():
            TLS_CONTEXT.load_verify_locations(cafile=system_bundle)
            break


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_constant)


def file_hashes(path):
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(128 * 1024), b""):
            sha256.update(block)
            git_sha1.update(block)
    return size, sha256.hexdigest(), git_sha1.hexdigest()


def validate_file(path, repository_path):
    """One JSON file is decoded at a time in the coordinator, never in workers."""
    if repository_path.endswith(".pdf"):
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("Missing PDF header")
            stream.seek(max(0, path.stat().st_size - 2048))
            if b"%%EOF" not in stream.read():
                raise ValueError("Missing PDF EOF marker")
        return "valid_pdf_envelope"
    if not repository_path.endswith(".json"):
        if not path.read_text(encoding="utf-8").strip():
            raise ValueError("Empty source document")
        return "valid_utf8_text"
    records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty top-level JSON array")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Expected an array of JSON objects")
    if repository_path == "data/competitions.json":
        for record in records:
            for key in ("competition_id", "season_id", "season_name"):
                if key not in record:
                    raise ValueError(f"Competition missing {key}")
    elif repository_path.startswith("data/matches/"):
        season_id = int(Path(repository_path).stem)
        for record in records:
            if not isinstance(record.get("match_id"), int):
                raise ValueError("Invalid match ID")
            if record.get("competition", {}).get("competition_id") != 11:
                raise ValueError("Match has wrong competition")
            if record.get("season", {}).get("season_id") != season_id:
                raise ValueError("Match has wrong season")
            for side in ("home", "away"):
                if not isinstance(record.get(f"{side}_team", {}).get(f"{side}_team_id"), int):
                    raise ValueError("Missing home/away team ID")
    elif repository_path.startswith("data/events/"):
        for record in records:
            if not isinstance(record.get("id"), str) or not record["id"]:
                raise ValueError("Event missing ID")
            if not isinstance(record.get("index"), int):
                raise ValueError("Event missing integer index")
            if not isinstance(record.get("type"), dict) or "id" not in record["type"]:
                raise ValueError("Event missing type")
            if not all(key in record for key in ("period", "timestamp")):
                raise ValueError("Event missing period/timestamp")
    elif repository_path.startswith("data/lineups/"):
        if len(records) != 2:
            raise ValueError("Expected two team lineup objects")
        for record in records:
            if not isinstance(record.get("team_id"), int) or not isinstance(record.get("lineup"), list):
                raise ValueError("Invalid team lineup")
            for player in record["lineup"]:
                if not isinstance(player, dict) or not isinstance(player.get("player_id"), int):
                    raise ValueError("Invalid lineup player")
                if "positions" in player and not isinstance(player["positions"], list):
                    raise ValueError("Invalid player positions")
    return "valid_json_expected_shape"


def request(url, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        "User-Agent": "MessiBarcelonaResearch/1.0 (selective pinned open-data downloader)",
        "Accept-Encoding": "identity",
    }), timeout=timeout, context=TLS_CONTEXT)


def load_tree(root, offline, timeout, skip=False):
    path = root / "manifests/source-tree.json"
    status_path = root / "manifests/source-tree-status.json"
    if not path.exists() and not offline and not skip:
        temporary = path.with_suffix(".json.part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with request(TREE_URL, timeout) as response, temporary.open("wb") as stream:
                while block := response.read(128 * 1024):
                    stream.write(block)
            tree = read_json(temporary)
            if tree.get("truncated") or "tree" not in tree:
                raise ValueError("Git tree is truncated or invalid")
            os.replace(temporary, path)
            size, sha256, _ = file_hashes(path)
            write_json(status_path, {"status": "retrieved", "source_revision": REVISION, "source_url": TREE_URL,
                                    "retrieved_at_utc": utc_now(), "byte_size": size, "sha256": sha256,
                                    "response_tree_sha": tree["sha"]})
        except (OSError, ValueError) as exc:
            status = {"status": "unavailable", "source_revision": REVISION, "source_url": TREE_URL, "checked_at_utc": utc_now(), "error": str(exc)}
            if isinstance(exc, urllib.error.HTTPError):
                status["http_status"] = exc.code
                status["rate_limit_reset_epoch"] = exc.headers.get("X-RateLimit-Reset")
            write_json(status_path, status)
            print(f"Inventory unavailable: {exc}; raw download can continue.", flush=True)
        finally:
            temporary.unlink(missing_ok=True)
    if path.exists():
        tree = read_json(path)
        if tree.get("truncated") or not isinstance(tree.get("tree"), list):
            raise ValueError("Invalid/truncated cached Git tree")
        return {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}
    return {}


def select_seasons(competitions):
    wanted = {f"{year}/{year + 1}" for year in range(2004, 2021)}
    seasons = [record for record in competitions if record["competition_id"] == 11 and record["season_name"] in wanted]
    if len(seasons) != 17 or len({s["season_name"] for s in seasons}) != 17 or len({s["season_id"] for s in seasons}) != 17:
        raise ValueError("Expected exactly one La Liga index for each requested season")
    return sorted(seasons, key=lambda s: s["season_name"])


def select_fixtures(raw, seasons):
    fixtures, ids, fixture_keys, duplicates = [], set(), set(), []
    for season in seasons:
        for match in read_json(raw / f"data/matches/11/{season['season_id']}.json"):
            home, away = match["home_team"]["home_team_id"], match["away_team"]["away_team_id"]
            if TEAM_ID not in (home, away):
                continue
            key = (match["match_date"], home, away)
            if match["match_id"] in ids or key in fixture_keys:
                duplicates.append({"match_id": match["match_id"], "fixture_key": key})
            ids.add(match["match_id"])
            fixture_keys.add(key)
            fixtures.append(match)
    if duplicates:
        raise ValueError(f"Duplicate Barcelona match IDs/fixtures: {duplicates}")
    return sorted(fixtures, key=lambda m: (m["match_date"], m["match_id"]))


class Downloader:
    def __init__(self, args, tree):
        self.args, self.tree = args, tree
        self.stop_requested = threading.Event()
        self.root = args.project_root.resolve()
        self.raw = self.root / f"data/raw/statsbomb/{REVISION}"
        self.manifest_path = self.root / "manifests/download-manifest.csv"
        self.rows = {}
        if self.manifest_path.exists():
            with self.manifest_path.open(newline="", encoding="utf-8") as stream:
                self.rows = {row["repository_path"]: row for row in csv.DictReader(stream)}

    def save(self):
        write_csv(self.manifest_path, [self.rows[path] for path in sorted(self.rows)], MANIFEST_FIELDS)

    def row(self, path):
        old = self.rows.get(path, {})
        expected = self.tree.get(path, {})
        return {**{field: "" for field in MANIFEST_FIELDS}, **old,
                "source_revision": REVISION, "repository_path": path,
                "source_url": RAW_BASE + urllib.parse.quote(path, safe="/"),
                "local_path": (self.raw / path).relative_to(self.root).as_posix(),
                "expected_byte_size": expected.get("size", ""),
                "expected_git_blob_sha1": expected.get("sha", "")}

    def inspect(self, path, row, compare_previous=False):
        size, sha256, git_sha1 = file_hashes(path)
        if row["expected_byte_size"] != "" and size != int(row["expected_byte_size"]):
            raise ValueError("Byte size differs from pinned Git tree")
        if row["expected_git_blob_sha1"] and git_sha1 != row["expected_git_blob_sha1"]:
            raise ValueError("Git blob SHA-1 differs from pinned Git tree")
        if compare_previous and row["sha256"] and sha256 != row["sha256"]:
            raise ValueError("SHA-256 differs from previous manifest")
        validation = validate_file(path, row["repository_path"])
        row.update(byte_size=size, sha256=sha256, git_blob_sha1=git_sha1,
                   validation_status=validation, verified_at_utc=utc_now(), error="",
                   integrity_status="pinned_git_tree_verified" if row["expected_git_blob_sha1"] else "local_sha256_only")

    def transfer(self, row):
        target = self.root / row["local_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        for attempt in range(1, self.args.retries + 1):
            try:
                if self.stop_requested.is_set():
                    raise InterruptedError("Download interrupted")
                deadline = time.monotonic() + self.args.file_timeout
                with request(row["source_url"], self.args.timeout) as response, temporary.open("wb") as stream:
                    content_length = response.headers.get("Content-Length")
                    size = 0
                    while block := response.read(128 * 1024):
                        if self.stop_requested.is_set():
                            raise InterruptedError("Download interrupted")
                        if time.monotonic() > deadline:
                            raise TimeoutError("Per-file time limit exceeded")
                        stream.write(block)
                        size += len(block)
                    stream.flush()
                    os.fsync(stream.fileno())
                if content_length is not None and size != int(content_length):
                    raise ValueError("HTTP Content-Length mismatch")
                if row["expected_byte_size"] != "" and size != int(row["expected_byte_size"]):
                    raise ValueError("Downloaded byte size differs from pinned Git tree")
                if row["expected_git_blob_sha1"] and file_hashes(temporary)[2] != row["expected_git_blob_sha1"]:
                    raise ValueError("Downloaded Git blob SHA-1 differs from pinned Git tree")
                return row, temporary, attempt, ""
            except (OSError, ValueError, urllib.error.URLError) as exc:
                temporary.unlink(missing_ok=True)
                permanent = isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 404, 410, 422)
                if attempt == self.args.retries or permanent or self.stop_requested.is_set():
                    return row, None, attempt, str(exc)
                delay = min(30, 2 ** (attempt - 1)) + random.random()
                if isinstance(exc, urllib.error.HTTPError):
                    retry_after = exc.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        if int(retry_after) > 60:
                            return row, None, attempt, f"{exc}; Retry-After {retry_after}s exceeds automatic wait; rerun later"
                        delay = max(delay, int(retry_after))
                self.stop_requested.wait(delay)
        raise AssertionError("unreachable")

    def ensure(self, paths):
        pending = []
        for repository_path in paths:
            row = self.row(repository_path)
            target = self.root / row["local_path"]
            if self.tree and repository_path not in self.tree:
                row.update(download_status="missing_from_pinned_tree", validation_status="failed", error="Path not present in pinned Git inventory")
            else:
                try:
                    self.inspect(target, row, compare_previous=True)
                    row["download_status"] = "verified_cached"
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    row.update(download_status="pending", validation_status="pending", error=str(exc))
                    if self.args.offline:
                        row.update(download_status="failed", validation_status="failed")
                    else:
                        pending.append(row)
            self.rows[repository_path] = row
        self.save()
        if pending:
            print(f"Downloading {len(pending)} files with {self.args.workers} workers...", flush=True)
            # Network workers stream bytes only; the coordinator decodes one JSON at a time.
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.args.workers)
            futures = []
            try:
                futures = [pool.submit(self.transfer, row.copy()) for row in pending]
                for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    row, temporary, attempts, error = future.result()
                    row["attempts"] = attempts
                    try:
                        if error:
                            raise ValueError(error)
                        self.inspect(temporary, row)
                        os.replace(temporary, self.root / row["local_path"])
                        row.update(download_status="downloaded", downloaded_at_utc=utc_now())
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        row.update(download_status="failed", validation_status="failed", error=str(exc))
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                    self.rows[row["repository_path"]] = row
                    if completed % 10 == 0 or completed == len(pending) or row["download_status"] == "failed":
                        self.save()
                        failures = sum(r["validation_status"] == "failed" for r in self.rows.values())
                        print(f"  {completed}/{len(pending)} finished; {failures} failed", flush=True)
            except BaseException:
                self.stop_requested.set()
                raise
            finally:
                # Cancel queued transfers on interruption; at most workers active
                # requests finish within their bounded network/file timeouts.
                pool.shutdown(wait=True, cancel_futures=True)
        failures = [path for path in paths if self.rows[path]["validation_status"] not in
                    ("valid_json_expected_shape", "valid_pdf_envelope", "valid_utf8_text")]
        if failures:
            raise RuntimeError(f"{len(failures)} missing/failed files; see {self.manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retries", type=int, default=4, help="Maximum network attempts per file")
    parser.add_argument("--timeout", type=float, default=45, help="Socket timeout in seconds")
    parser.add_argument("--file-timeout", type=float, default=180, help="Total per-file transfer time limit")
    parser.add_argument("--offline", action="store_true", help="Revalidate cached files without network access")
    parser.add_argument("--metadata-only", action="store_true", help="Fetch only competition/season indexes and official documentation")
    parser.add_argument("--skip-tree", action="store_true", help="Skip fetching optional API inventory; still use a cached tree")
    args = parser.parse_args()
    if not 1 <= args.workers <= 6 or not 1 <= args.retries <= 8 or min(args.timeout, args.file_timeout) <= 0:
        parser.error("workers must be 1-6; retries 1-8; timeouts positive")
    root = args.project_root.resolve()
    status_path = root / "reports/acquisition-status.json"
    started = utc_now()
    write_json(status_path, {"status": "running", "source_revision": REVISION, "started_at_utc": started})
    try:
        tree = load_tree(root, args.offline, args.timeout, args.skip_tree)
        downloader = Downloader(args, tree)
        downloader.ensure(["data/competitions.json", *DOCS])
        seasons = select_seasons(read_json(downloader.raw / "data/competitions.json"))
        indexes = [f"data/matches/11/{season['season_id']}.json" for season in seasons]
        downloader.ensure(indexes)
        fixtures = select_fixtures(downloader.raw, seasons)
        write_json(root / "manifests/source-provenance.json", {
            "repository": f"https://github.com/{REPOSITORY}", "source_revision": REVISION,
            "raw_base_url": RAW_BASE, "inventory_url": TREE_URL, "inventory_available": bool(tree),
            "competition_id": 11, "team_id": TEAM_ID, "messi_player_id": MESSI_ID,
            "seasons": [{"season_id": s["season_id"], "season_name": s["season_name"]} for s in seasons],
            "selected_fixture_count": len(fixtures), "duplicate_selected_ids_or_fixtures": 0,
            "selection": "Barcelona home or away; all selected fixtures retained regardless of Messi participation",
            "raw_inputs_preserved": True, "updated_at_utc": utc_now(),
        })
        expected = ["data/competitions.json", *DOCS, *indexes]
        if not args.metadata_only:
            match_paths = [f"data/{kind}/{m['match_id']}.json" for m in fixtures for kind in ("events", "lineups")]
            expected.extend(match_paths)
            downloader.ensure(match_paths)
        rows = [downloader.rows[path] for path in expected]
        summary = {
            "status": "metadata_ready" if args.metadata_only else "downloaded_pending_participation_checks",
            "source_revision": REVISION, "started_at_utc": started, "finished_at_utc": utc_now(),
            "selected_fixture_count": len(fixtures), "season_count": len(seasons),
            "expected_fixtures": 524, "fixture_difference_from_expected": len(fixtures) - 524,
            "files_verified": len(rows), "total_bytes": sum(int(r["byte_size"]) for r in rows),
            "events_files": sum(r["repository_path"].startswith("data/events/") for r in rows),
            "lineup_files": sum(r["repository_path"].startswith("data/lineups/") for r in rows),
            "pinned_git_tree_verified_files": sum(r["integrity_status"] == "pinned_git_tree_verified" for r in rows),
            "failed_files": [], "metadata_only": args.metadata_only,
            "download_manifest_sha256": file_hashes(downloader.manifest_path)[1],
        }
        write_json(root / "reports/download-summary.json", summary)
        write_json(status_path, summary)
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        write_json(status_path, {"status": "incomplete", "source_revision": REVISION, "started_at_utc": started,
                                 "finished_at_utc": utc_now(), "error": str(exc)})
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        write_json(status_path, {"status": "interrupted", "source_revision": REVISION, "started_at_utc": started,
                                 "finished_at_utc": utc_now(), "resume": "Rerun the same command; completed files are revalidated."})
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
