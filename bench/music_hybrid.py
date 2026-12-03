"""Evaluate CLAP and MERT reciprocal rank fusion on the SBS held-out candidate lists."""

import hashlib
import json
from pathlib import Path

import numpy as np


def _preferences(dataset, axis, splits):
    """Read judged pairs from the fixed SBS candidate lists for one retrieval axis."""
    folder = Path(dataset) / "profiles"
    feature_path = folder / "hybrid_features.npz"
    protocol_bytes = (folder / "hybrid_protocol.json").read_bytes()
    receipt = json.loads((folder / "hybrid_fit.json").read_text(encoding="utf-8"))
    checksum = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    if checksum != receipt["features_sha256"] or hashlib.sha256(protocol_bytes).hexdigest() != receipt["protocol_sha256"]:
        raise ValueError("Hybrid ranks or protocol differ from the SBS release receipt")
    protocol = json.loads(protocol_bytes)
    if protocol["components"] != ["clap", "mert"] or protocol["rrf_k"] != 20:
        raise ValueError("Expected CLAP and MERT reciprocal ranks with k=20")

    with np.load(feature_path, allow_pickle=False) as data:
        axis_rows = data["axis"] == axis
        labels = data["split"]
        groups = data["group_id"]
        # The two orientations of a listener judgment must stay in the same split.
        group_splits = set(zip(groups[axis_rows].tolist(), labels[axis_rows].tolist()))
        if len(group_splits) != len(set(groups[axis_rows])):
            raise ValueError("A Hybrid comparison group spans multiple splits")
        index = np.flatnonzero(axis_rows & np.isin(labels, splits))
        if not len(index):
            raise ValueError(f"No Hybrid comparisons for axis {axis!r} in {', '.join(splits)}")
        positive = data["preferred_position"][index]
        negative = data["less_preferred_position"][index]
        counts = data["candidate_count"][index]
        if (np.any(positive == negative) or np.any(positive < 0) or np.any(negative < 0)
                or np.any(positive >= counts) or np.any(negative >= counts)):
            raise ValueError("Invalid judged positions in the Hybrid candidate lists")
        gaps = []
        for model in protocol["components"]:
            ranks = data["rank_" + model]
            if np.any(counts > ranks.shape[1]):
                raise ValueError("Hybrid candidate count exceeds rank matrix width")
            pos = ranks[index, positive].astype(np.float64)
            neg = ranks[index, negative].astype(np.float64)
            if (not np.isfinite(pos).all() or not np.isfinite(neg).all()
                    or np.any(pos < 1) or np.any(neg < 1) or np.any(pos > counts) or np.any(neg > counts)):
                raise ValueError("Invalid component rank for a judged candidate")
            k = protocol["rrf_k"]
            gaps.append(1.0 / (k + pos) - 1.0 / (k + neg))

    return protocol, checksum, labels[index], groups[index], gaps


def _score(margins, groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    wins = margins > 1e-12
    ties = np.abs(margins) <= 1e-12
    return {
        "wins": int(wins.sum()),
        "ties": int(ties.sum()),
        "losses": int((~(wins | ties)).sum()),
        "accuracy": float(np.average(wins + 0.5 * ties, weights=weights)),
        "strict_accuracy": float(np.average(wins, weights=weights)),
    }


def evaluate_hybrid(dataset: Path, axis: str, weights: Path | None) -> dict:
    protocol, checksum, _, groups, (clap, mert) = _preferences(dataset, axis, ["test"])
    baseline = _score(clap + mert, groups)
    report = {
        "profile": "hybrid",
        "axis": axis,
        "split": "test",
        "rows": len(groups),
        "units": len(set(groups)),
        "features_sha256": checksum,
        "metric": "Preference accuracy, averaged per comparison group with half credit for ties",
        "baseline": baseline,
    }
    if weights is None:
        return report
    head = json.loads(weights.read_text(encoding="utf-8"))
    identity = (head["format"], head["profile"], head["axis"], head["rrf_k"], head["features_sha256"])
    if identity != ("oboro.music-rrf.v1", "hybrid", axis, protocol["rrf_k"], checksum):
        raise ValueError("Hybrid weights belong to a different profile, axis, protocol or feature bank")
    mixture = head["weights"]
    if set(mixture) != {"clap", "mert"}:
        raise ValueError("Expected Hybrid weights for clap and mert")
    for value in mixture.values():
        if type(value) not in (float, int) or not np.isfinite(value) or not 0 <= value <= 2:
            raise ValueError("Expected finite nonnegative Hybrid weights")
    if abs(sum(mixture.values()) - 2) > 1e-12:
        raise ValueError("Hybrid component weights must sum to two")
    adapted = _score(mixture["clap"] * clap + mixture["mert"] * mert, groups)
    report.update(adapted=adapted, change_percentage_points=100 * (adapted["accuracy"] - baseline["accuracy"]))
    return report
