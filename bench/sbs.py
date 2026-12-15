"""Offline evaluation of complete submissions to the frozen SBS Music Benchmark.

Protocol and table revisions are documented in docs/en/music.md and docs/ru/music.md.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

DATASET = "oboro-ai/SBS-Music-Benchmark"
REVISION = "08c58369b26fece27d3b93fbb3876086d47db051"
# Pin the benchmark tables themselves. Documentation-only changes can keep these hashes.
DIGESTS = {
    "recordings": "4c56877789fd9506e9c5f69bfce737dcc0f91ec6fa8ca6f5442ebfb9dd7780a6",
    "triplets": "e2370d7e9621cdcd3122410d4df2426ab1770a9b4a556d33757f2651104e9131",
    "captions": "5d470ce0bde7df08f5d4a5bacde301b501beb4b0591ee51b53e1f6dee1a11aa5",
    "tags": "ec5a0e55b6bf93d663537cf33f3cb096f8a9bee7cc344cfc027fcf749e9bd5b7",
}
AXES = {
    "drum_rhythm": 264, "drum_timbre": 264, "genre": 706, "instrument": 699,
    "kick_pattern": 54, "kick_timbre": 128, "melody": 513, "mood_arousal": 63,
    "mood_valence": 35, "overall": 22, "perceived_tempo": 381, "vocals": 465,
}
SEARCH = {"captions": (345, 2095), "tags": (1151, 2413)}


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return row


def decode(raw: str) -> dict:
    row = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    return row


def _table(root: Path, name: str) -> dict:
    raw = (root / "jsonl" / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"SBS benchmark checksum mismatch for {name}")
    return {row["id"]: row for row in map(json.loads, raw.splitlines())}


def _matched(path: Path, truth: dict):
    # Stream one ranking at a time. Never use row position as the example ID.
    remaining = set(truth)
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = decode(line)
            key = row.get("id")
            if not isinstance(key, str) or key not in remaining:
                raise ValueError("Unknown or duplicate prediction")
            remaining.remove(key)
            yield truth[key], row
    if remaining:
        raise ValueError("Incomplete submission")


def summarize(correct: dict) -> dict:
    axes = {
        axis: {"correct": correct[axis], "total": size, "accuracy": correct[axis] / size}
        for axis, size in AXES.items()
    }
    return {
        "comparisons": sum(AXES.values()),
        "correct": sum(row["correct"] for row in axes.values()),
        "macro_accuracy": mean(row["accuracy"] for row in axes.values()),
        "per_axis": axes,
    }


def _triplets(path: Path, truth: dict) -> dict:
    wins = {"global": Counter(), "specialist": Counter()}
    for example, row in _matched(path, truth):
        for mode, counts in wins.items():
            pair = row.get(mode)
            if (not isinstance(pair, list) or len(pair) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)):
                raise ValueError("Expected two finite scores for each audio mode")
            counts[example["axis"]] += pair[0] > pair[1]
    return {mode: summarize(counts) for mode, counts in wins.items()}


def _rank(row: dict, targets: set, gallery: set) -> int:
    full = "ranked_ids" in row
    if full and ("rank" in row or "top5" in row):
        raise ValueError("Conflicting prediction formats")
    ordered = row.get("ranked_ids" if full else "top5")
    size = len(gallery) if full else 5
    if (not isinstance(ordered, list) or len(ordered) != size or
            not all(isinstance(item, str) and item in gallery for item in ordered) or
            len(set(ordered)) != size):
        raise ValueError("Invalid candidate list")
    first = next((i for i, item in enumerate(ordered, 1) if item in targets), None)
    if full:
        if first is None:
            raise ValueError("No relevant candidate in the gallery")
        return first
    rank = row.get("rank")
    if type(rank) is not int or not 1 <= rank <= len(gallery) - len(targets) + 1:
        raise ValueError("Impossible first relevant rank")
    if first != (rank if rank <= 5 else None):
        raise ValueError("First relevant rank disagrees with top five")
    return rank


def _search(path: Path, truth: dict, gallery: set) -> dict:
    ranks = []
    for query, row in _matched(path, truth):
        targets = {query["target_id"]} if "target_id" in query else set(query["target_ids"])
        ranks.append(_rank(row, targets, gallery))
    return {
        "queries": len(ranks), "gallery": len(gallery),
        **{f"hits_at_{k}": sum(rank <= k for rank in ranks) for k in (1, 5, 10)},
        "mrr": mean(1 / rank for rank in ranks), "median_rank": median(ranks),
    }


def score(dataset: Path, predictions: Path) -> dict:
    """Return scores in the benchmark scorer's format for all four tasks."""
    catalog = _table(dataset, "recordings")
    captions = {key for key, row in catalog.items() if row["in_caption_gallery"]}
    return {
        "triplets": _triplets(predictions / "triplets.jsonl", _table(dataset, "triplets")),
        "captions": _search(predictions / "captions.jsonl", _table(dataset, "captions"), captions),
        "tags": _search(predictions / "tags.jsonl", _table(dataset, "tags"), set(catalog)),
    }
