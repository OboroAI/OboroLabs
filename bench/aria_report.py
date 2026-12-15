"""Validate Aria 1.1 aggregate measurements and compare the two native editions."""

import math
from pathlib import Path

from bench.sbs import AXES, DATASET, REVISION, SEARCH, decode, summarize


def _count(value: int, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("Invalid SBS count")
    return value


def _rate(value: float) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Invalid SBS rate")
    return value


def _audio(data: dict) -> dict:
    axes = data["per_axis"]
    if set(axes) != set(AXES):
        raise ValueError("Unexpected SBS axis coverage")
    counts = {}
    for axis, total in AXES.items():
        row = axes[axis]
        counts[axis] = _count(row["correct"], total)
        if (_count(row["total"], total) != total or
                not math.isclose(_rate(row["accuracy"]), counts[axis] / total)):
            raise ValueError("SBS axis counts and accuracy disagree")
    summary = summarize(counts)
    for field in ("comparisons", "correct"):
        if _count(data[field], summary["comparisons"]) != summary[field]:
            raise ValueError("Inconsistent SBS triplet totals")
    if not math.isclose(_rate(data["macro_accuracy"]), summary["macro_accuracy"]):
        raise ValueError("Invalid SBS macro accuracy")
    return {key: summary[key] for key in ("correct", "macro_accuracy")}


def _search(data: dict, queries: int, gallery: int) -> dict:
    if _count(data["queries"], queries) != queries or _count(data["gallery"], gallery) != gallery:
        raise ValueError("Invalid SBS retrieval coverage")
    h1, h5, h10 = (_count(data[f"hits_at_{k}"], queries) for k in (1, 5, 10))
    if not h1 <= h5 <= h10:
        raise ValueError("Inconsistent hit counts")
    middle = _count(data["median_rank"], gallery)
    if not middle or any((middle <= k) != (n > queries // 2) for k, n in [(1, h1), (5, h5), (10, h10)]):
        raise ValueError("Median rank disagrees with hits")
    # Bound reciprocal rank using the best and worst position in each known bucket.
    mrr = _rate(data["mrr"])
    lo = h1 + (h5 - h1) / 5 + (h10 - h5) / 10 + (queries - h10) / gallery
    hi = h1 + (h5 - h1) / 2 + (h10 - h5) / 6 + (queries - h10) / 11
    if not lo - 1e-10 <= queries * mrr <= hi + 1e-10:
        raise ValueError("MRR disagrees with hits")
    return {"hits_at_1": h1, "hits_at_5": h5, "hits_at_10": h10, "mrr": mrr, "median_rank": middle}


def aria_report(path: Path) -> dict:
    """Emit only known labels and validated numbers, never arbitrary run metadata."""
    data = decode(path.read_text(encoding="utf-8"))
    try:
        run = data["run"]
        if (run["dataset"] != DATASET or run["dataset_revision"] != REVISION or
                run["model"] != "oboro-ai/Oboro-Aria-1.1" or run["split"] != "test"):
            raise ValueError("Expected Aria 1.1 on the SBS Music Benchmark test split")
        result = {}
        for mode in ("global", "specialist"):
            result[mode] = {"comparisons": sum(AXES.values())}
        for task, (queries, gallery) in SEARCH.items():
            result[task] = {"queries": queries, "gallery": gallery}
        for edition in ("Full", "Lite"):
            scores = data["results"][edition]
            for mode in ("global", "specialist"):
                result[mode][edition] = _audio(scores["triplets"][mode])
            for task, shape in SEARCH.items():
                result[task][edition] = _search(scores[task], *shape)
        for task in result.values():
            task["full_minus_lite"] = {k: v - task["Lite"][k] for k, v in task["Full"].items()}
        return result
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed Aria result bundle") from error
