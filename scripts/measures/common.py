"""Shared constants and helpers for building the match measures.

Reads data/raw and data/processed; writes only to data/measures/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
EVENTS_DIR = ROOT / "data" / "raw" / "statsbomb" / REVISION / "data" / "events"
PROCESSED = ROOT / "data" / "processed"
MEASURES = ROOT / "data" / "measures"
OVERRIDES = ROOT / "manifests" / "exposure_overrides.csv"

MESSI_ID = 5503
TEAM_ID = 217

VIEWS = {"A": "all_nonpenalty", "B": "nonpenalty_excl_corner_freekick"}

# Pass types (StatsBomb ids)
CORNER, FREE_KICK, GOAL_KICK, KICK_OFF, THROW_IN = 61, 62, 63, 65, 67
SET_PIECE_PASS_TYPES = {CORNER: "Corner", FREE_KICK: "Free Kick", THROW_IN: "Throw-in",
                        GOAL_KICK: "Goal Kick", KICK_OFF: "Kick Off"}
PENALTY_SHOT_TYPE = 88
# Shot types 61 (Corner) and 62 (Free Kick): direct set-piece shots, left out of xT training
DIRECT_SET_PIECE_SHOT_TYPES = {61: "Corner", 62: "Free Kick"}
# Pass outcomes
PASS_LOST_OUTCOMES = {9: "Incomplete", 75: "Out", 76: "Pass Offside", 77: "Unknown"}
PASS_INJURY_CLEARANCE = 74
# "Won" outcomes. Duel/Interception: 4 Won, 16 Success In Play, 17 Success Out. 50/50: 4 Won, 3 Success To Team.
INTERCEPTION_WON = {4, 16, 17}
DUEL_WON = {4, 16, 17}
FIFTY_WON = {4, 3}
DRIBBLE_COMPLETE = 8

STOPPAGE_TYPES = {"Half End", "Injury Stoppage", "Referee Ball-Drop"}
# Events that put a player on the ball. Pressure, Dribbled Past, Foul Committed and
# administrative events are not on-ball.
ON_BALL_TYPES = {"Ball Receipt*", "Carry", "Pass", "Shot", "Dribble", "Ball Recovery", "Interception",
                 "Clearance", "Block", "Duel", "50/50", "Miscontrol", "Dispossessed", "Goal Keeper",
                 "Foul Won", "Shield"}

GRID_X, GRID_Y, CELL = 12, 8, 10.0


def kind(e):
    return e.get("type", {}).get("name")


def sub_id(e, key, field):
    return (e.get(key) or {}).get(field, {}).get("id")


def is_messi(e):
    return e.get("player", {}).get("id") == MESSI_ID and e.get("team", {}).get("id") == TEAM_ID


def foul_advantage(e, by_id):
    """True if this Foul Won, or its paired Foul Committed (via related_events), has advantage: true."""
    if (e.get("foul_won") or {}).get("advantage"):
        return True
    for rid in e.get("related_events", []):
        r = by_id.get(rid)
        if r is not None and kind(r) == "Foul Committed" and (r.get("foul_committed") or {}).get("advantage"):
            return True
    return False


def is_on_ball(e):
    t = kind(e)
    if t not in ON_BALL_TYPES:
        return False
    if t == "Ball Receipt*" and sub_id(e, "ball_receipt", "outcome") is not None:
        return False  # incomplete receipt: never had the ball
    if t == "Ball Recovery" and (e.get("ball_recovery") or {}).get("recovery_failure"):
        return False
    return True


def cell_of(loc):
    """12 x 8 grid of 10x10 cells. Boundary goes into the higher cell; x=120 / y=80 into the last.
    Returns (cell_id, clamped) where cell_id = cx * 8 + cy."""
    x, y = float(loc[0]), float(loc[1])
    clamped = not (0 <= x <= 120 and 0 <= y <= 80)
    x = min(max(x, 0.0), 120.0)
    y = min(max(y, 0.0), 80.0)
    cx = min(int(x // CELL), GRID_X - 1)
    cy = min(int(y // CELL), GRID_Y - 1)
    return cx * GRID_Y + cy, clamped


def load_events(match_id):
    with open(EVENTS_DIR / f"{match_id}.json", encoding="utf-8") as fh:
        ev = json.load(fh)
    ev.sort(key=lambda e: e["index"])
    return ev


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_overrides():
    rows = read_csv(OVERRIDES)
    return {int(r["match_id"]): r for r in rows}


def load_intervals(overrides):
    """Verified (reconciled) Messi intervals per match, with the manual correction applied.
    Returns {match_id: [(period, start_index, end_index_exclusive), ...]}."""
    out = {}
    for r in read_csv(PROCESSED / "playing_intervals.csv"):
        mid = int(r["match_id"])
        ov = overrides.get(mid)
        num = int(r["interval_number"])
        if ov is not None:
            keep = {int(x) for x in ov["keep_interval_numbers"].split(";")}
            if num not in keep:
                continue
        elif r["status"] != "reconciled":
            continue
        out.setdefault(mid, []).append((int(r["period"]), int(float(r["start_index"])),
                                        int(float(r["end_index_exclusive"]))))
    return out


def in_intervals(e, intervals, cutoff_index=None):
    if cutoff_index is not None and e["index"] >= cutoff_index:
        return False
    return any(p == e["period"] and s <= e["index"] < x for p, s, x in intervals)
