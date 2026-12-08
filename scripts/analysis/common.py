"""Shared paths and constants. The rules they implement are described in docs/method.md."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATCHES = ROOT / "data/processed/matches.csv"
OVERRIDES = ROOT / "manifests/exposure_overrides.csv"
MEASURES = ROOT / "data/measures/messi_match_measures.csv"
OPPONENT = ROOT / "data/opponent-strength/match_opponent_strength.csv"
EVENTS = ROOT / "data/raw/statsbomb/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/data/events"
OUT_DATA = ROOT / "data/analysis"
OUT_RESULTS = ROOT / "results"
SAMPLE = OUT_DATA / "sample.csv"
BOOT = OUT_DATA / "bootstrap_main.csv"
RESULTS = OUT_RESULTS / "results.json"
VERIFY = OUT_RESULTS / "verification.json"

BARCELONA, MESSI, OVERRIDE_MATCH = 217, 5503, 70284
SEASONS = [f"{y}/{y + 1}" for y in range(2006, 2021)]
MIN_MINUTES, EXPECTED_N = 60, 442
N_BOOT, SEED, N_LUCK = 10_000, 20261129, 100
PER_DRIBBLES, THRESHOLD = 2, 10.0
PCTS = (2.5, 97.5)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
