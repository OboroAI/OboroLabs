"""Evaluate frozen music embeddings and optional Model Improvement Lab distance weights."""

import hashlib
import json
from pathlib import Path

import numpy as np

DIMENSIONS = {"mert": 768, "mert-mixed": 768, "clap": 512, "music-clap": 512, "muq": 512}
SPLITS = {"train", "validation", "test"}
TOLERANCE = 1e-8


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {path.name} at line {number}")
            yield record


def _catalog(path: Path) -> dict[str, str]:
    splits = {}
    groups = {}
    for row in _rows(path):
        item, split = row["id"], row["split"]
        if not isinstance(item, str) or not item or item in splits or split not in SPLITS:
            raise ValueError(f"Invalid or duplicate item or split in {path.name}")
        if row.get("group"):
            group = (row.get("source"), row["group"])
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Source group crosses splits in {path.name}")
        splits[item] = split
    return splits


def _test_units(path: Path, splits: dict[str, str], axis: str) -> tuple[list, int]:
    triplets = []
    judgments = {}
    test_judgments = {}
    for row in _rows(path):
        if row["axis"] != axis:
            continue
        split = row["split"]
        keys = (row["anchor"], row["positive"], row["negative"])
        if split not in SPLITS or len(set(keys)) != 3 or any(splits.get(k) != split for k in keys):
            raise ValueError(f"Unknown, repeated or cross-split recording in {axis} triplet")
        if axis == "overall":
            pair = (*sorted(keys[:2]), keys[2])
            judgment = row.get("comparison_id")
            if not isinstance(judgment, str) or not judgment or judgments.setdefault(judgment, pair) != pair:
                raise ValueError("Missing or inconsistent overall comparison_id")
            if split == "test":
                test_judgments[judgment] = pair
        if split == "test":
            triplets.append(keys)
    if not triplets:
        raise ValueError(f"No test triplets for axis {axis!r}")
    if len(set(triplets)) != len(triplets):
        raise ValueError(f"Duplicate test triplet for axis {axis!r}")
    return (list(test_judgments.values()) if axis == "overall" else triplets), len(triplets)


def _verify_encoder(root: Path, profile: str, spec: dict, checksum: str) -> None:
    bank_dir = root / "encoder_bank"
    if profile == "muq":
        receipt = json.loads((bank_dir / "muq.json").read_text(encoding="utf-8"))
        expected = (receipt["repository"], receipt["revision"], receipt["output_sha256"])
    else:
        name = "provenance_worker.json" if profile in ("mert", "clap") else "provenance.json"
        receipt = json.loads((bank_dir / name).read_text(encoding="utf-8"))
        model = receipt["models"][profile.replace("-", "_")]
        expected = (model["repo"], model["revision"], model["file_sha256"])
    if expected != (spec["id"], spec["revision"], checksum):
        raise ValueError("Encoder identity or bank checksum differs from the SBS receipt")


def _vectors(path: Path, catalog: dict[str, str], dim: int) -> tuple[dict, np.ndarray]:
    with np.load(path, allow_pickle=False) as bank:
        ids = bank["ids"].tolist()
        raw = bank["vectors"]
        if not isinstance(ids, list) or not all(isinstance(k, str) for k in ids):
            raise ValueError("Bank ids must be a one-dimensional string array")
        if len(set(ids)) != len(ids) or set(ids) != catalog.keys():
            raise ValueError("Bank ids and item catalog differ or contain duplicates")
        if raw.shape != (len(ids), dim) or raw.dtype.kind != "f":
            raise ValueError(f"Expected a floating-point embedding matrix with {dim} columns")
        vectors = raw.astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Bank contains a nonfinite or zero-norm embedding")
    return {key: i for i, key in enumerate(ids)}, vectors / norms


def _load_head(path: Path, profile: str, axis: str, spec: dict, hashes: dict) -> np.ndarray:
    head = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(head, dict) or head.get("format") != "oboro.music-metric.v1":
        raise ValueError("Expected an oboro.music-metric.v1 weight file")
    if head.get("profile") != profile or head.get("axis") != axis:
        raise ValueError("Weight profile or axis differs from requested benchmark")
    if head.get("encoder") != spec["id"] or head.get("encoder_revision") != spec["revision"]:
        raise ValueError("Weight encoder or revision differs from the profile metadata")
    for key, digest in hashes.items():
        if head.get(key) != digest:
            raise ValueError(f"Weight file does not match the benchmark input ({key})")
    dim = spec["dimension"]
    weights = np.asarray(head["weights"])
    if weights.shape != (dim,) or weights.dtype.kind not in "iuf":
        raise ValueError(f"Expected {dim} numeric distance weights")
    weights = weights.astype(np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), dim):
        raise ValueError(f"Distance weights must be finite, nonnegative and sum to {dim}")
    return weights


def _credits(margins: np.ndarray) -> np.ndarray:
    loses = (margins < -TOLERANCE).any(axis=1)
    ties = (np.abs(margins) <= TOLERANCE).sum(axis=1)
    return np.where(loses, 0.0, 1.0 / (1 + ties))


def _summary(credit: np.ndarray) -> dict:
    return {
        "wins": int((credit == 1).sum()),
        "losses": int((credit == 0).sum()),
        "ties": int(((credit > 0) & (credit < 1)).sum()),
        "accuracy": float(credit.mean()),
    }


def evaluate(dataset: Path, profile: str, axis: str, weights: Path | None) -> dict:
    if profile == "hybrid":
        from imagebench.music_hybrid import evaluate_hybrid

        return evaluate_hybrid(dataset, axis, weights)

    spec = json.loads((dataset / "profiles" / (profile + ".json")).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or type(spec.get("dimension")) is not int or spec["dimension"] <= 0:
        raise ValueError("Expected a positive embedding dimension in the profile metadata")
    if not spec.get("id") or not spec.get("revision") or spec["dimension"] != DIMENSIONS.get(profile, spec["dimension"]):
        raise ValueError("Missing encoder identity or invalid dimension in the profile metadata")
    root = dataset / "extensions/meertens_field" if profile == "muq" else dataset
    items_path, triplets_path = root / "items.jsonl", root / "triplets.jsonl"
    bank_path = root / "encoder_bank" / (profile.replace("-", "_") + ".npz")
    hashes = {"bank_sha256": _digest(bank_path), "items_sha256": _digest(items_path),
              "triplets_sha256": _digest(triplets_path)}
    if profile != "custom":
        _verify_encoder(root, profile, spec, hashes["bank_sha256"])
    head = _load_head(weights, profile, axis, spec, hashes) if weights else None
    catalog = _catalog(items_path)
    units, row_count = _test_units(triplets_path, catalog, axis)
    positions, vectors = _vectors(bank_path, catalog, spec["dimension"])
    # The overall judgment picks the closest unordered pair among all three pairs.
    # Ordinary triplets compare only the two distances from the anchor.
    baseline, adapted = [], []
    for start in range(0, len(units), 256):
        batch = units[start : start + 256]
        indices = np.array([[positions[key] for key in unit] for unit in batch])
        a, p, n = (vectors[column] for column in indices.T)
        positive = np.square(a - p)
        deltas = [np.square(a - n) - positive]
        if axis == "overall":
            deltas.append(np.square(p - n) - positive)
        baseline.append(_credits(np.column_stack([d.sum(axis=1) for d in deltas])))
        if head is not None:
            adapted.append(_credits(np.column_stack([np.einsum("ij,j->i", d, head) for d in deltas])))
    base_scores = np.concatenate(baseline)
    report = {
        "profile": profile, "axis": axis, "split": "test", "rows": row_count, "units": len(units),
        "encoder": spec["id"], "encoder_revision": spec["revision"],
        "unit": "odd_one_out_judgment" if axis == "overall" else "triplet",
        **hashes, "baseline": _summary(base_scores),
    }
    if adapted:
        head_scores = np.concatenate(adapted)
        report.update(
            weights_sha256=_digest(weights), adapted=_summary(head_scores),
            improved_units=int((head_scores > base_scores).sum()),
            regressed_units=int((head_scores < base_scores).sum()),
            unchanged_units=int((head_scores == base_scores).sum()),
            change_percentage_points=float(100 * (head_scores - base_scores).mean()),
        )
    return report
