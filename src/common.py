"""Shared paths and helpers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels"
RESULTS = ROOT / "results"
SEED = 7

for p in (PROC, RESULTS):
    p.mkdir(parents=True, exist_ok=True)


def save_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")
    print(f"wrote results/{name}")


def load_json(name):
    return json.loads((RESULTS / name).read_text())
