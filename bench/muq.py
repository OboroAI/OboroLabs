"""Measure MuQ text-to-audio retrieval from an offline SBS caption bank."""

import hashlib
import io
import re
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

MODEL = {
    "model": "OpenMuQ/MuQ-MuLan-large",
    "revision": "2e01c796b71dca71b45251384c04cd7b237c9020",
    "protocol": "sbs-caption-v1",
}
KIND = "muq-text-residual-v1"
DIM = 512
CUTOFFS = (1, 5, 10)


def _read(path: Path, expected: dict, keys: tuple[str, ...]) -> tuple[dict, str]:
    # Hash the bytes being evaluated. Never include a path, recording ID or raw
    # NumPy error (which can contain archive metadata) in the public report.
    raw = path.read_bytes()
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate NPZ members")
            data = {key: archive[key] for key in (*expected, *keys)}
            if not all(isinstance(field, np.ndarray) for field in data.values()):
                raise ValueError("Expected NumPy arrays")
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError, RuntimeError, ZlibError) as exc:
        raise ValueError("Invalid MuQ NPZ archive or missing fields") from exc
    for name, value in expected.items():
        field = data[name]
        if field.shape != () or field.dtype.kind != "U" or field.item() != value:
            raise ValueError(f"Unexpected MuQ {name}")
    return data, hashlib.sha256(raw).hexdigest()


def _matrix(data: dict, name: str, columns: int) -> np.ndarray:
    x = data[name]
    if (x.ndim != 2 or not x.shape[0] or x.shape[1] != columns
            or x.dtype != np.float32 or not np.isfinite(x).all()):
        raise ValueError(f"Expected a finite float32 MuQ {name} matrix with {columns} columns")
    return x


def _normalize(x: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Invalid or zero-norm MuQ embedding")
    return x / lengths


def _targets(bank: dict, gallery: int, queries: int) -> np.ndarray:
    for key, size in (("audio_ids", gallery), ("target_ids", queries)):
        ids = bank[key]
        if ids.shape != (size,) or ids.dtype.kind != "U" or any(not s.strip() for s in ids):
            raise ValueError(f"Invalid MuQ {key}")
    index = {item: i for i, item in enumerate(bank["audio_ids"])}
    if len(index) != gallery:
        raise ValueError("Duplicate MuQ audio IDs")
    try:
        return np.array([index[item] for item in bank["target_ids"]])
    except KeyError:
        raise ValueError("MuQ target missing from the gallery") from None


def _adapt(path: Path, text: np.ndarray, test_sha: str) -> tuple[np.ndarray, dict]:
    head, digest = _read(path, {**MODEL, "kind": KIND}, ("down", "up", "step", "train_sha256", "validation_sha256"))
    step = head["step"]
    if step.shape != () or step.dtype.kind not in "iu" or step.item() < 0:
        raise ValueError("Invalid MuQ adapter step")
    hashes = {}
    for key in ("train_sha256", "validation_sha256"):
        value = head[key]
        if value.shape != () or value.dtype.kind != "U" or not re.fullmatch("[0-9a-f]{64}", value.item()):
            raise ValueError(f"Invalid MuQ {key}")
        hashes[key] = value.item()
    if len({test_sha, *hashes.values()}) != 3:
        raise ValueError("MuQ train, validation and test banks must be distinct")
    up = _matrix(head, "up", DIM)
    down = _matrix(head, "down", len(up))
    if len(down) != DIM:
        raise ValueError("MuQ down matrix must have 512 rows")
    adapted = _normalize(text + (text @ down) @ up)
    return adapted, {"adapter_sha256": digest, "kind": KIND, "step": step.item(), "rank": len(up), **hashes}


def _cosine(text: np.ndarray, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Equal scores retain the original gallery order.
    scores = text @ audio.T
    if not np.isfinite(scores).all():
        raise ValueError("Invalid MuQ retrieval scores")
    return scores, np.argsort(-scores, axis=1, kind="stable")


def _ranks(order: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return 1 + np.argmax(order == targets[:, None], axis=1)


def _metrics(ranks: np.ndarray) -> dict:
    metrics = {}
    for k in CUTOFFS:
        hits = int(np.count_nonzero(ranks <= k))
        metrics[f"hits_at_{k}"] = hits
        metrics[f"hit_at_{k}"] = hits / len(ranks)
    metrics["mrr"] = float(np.mean(1.0 / ranks))
    return metrics


def evaluate(bank: Path, adapter: Path | None = None, tag_covariance: Path | None = None) -> dict:
    """Return aggregate test scores, optionally paired with a frozen text adapter."""
    if tag_covariance is not None and adapter is None:
        raise ValueError("--tag-covariance requires --adapter")
    data, digest = _read(bank, {**MODEL, "split": "test"}, ("audio", "text", "audio_ids", "target_ids"))
    # Some BLAS implementations set floating-point flags even for finite
    # products. Validate norms and score matrices directly on every platform.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        audio = _normalize(_matrix(data, "audio", DIM))
        text = _normalize(_matrix(data, "text", DIM))
        targets = _targets(data, len(audio), len(text))
        base = _ranks(_cosine(text, audio)[1], targets)
        report = {
            **MODEL, "split": "test", "bank_sha256": digest,
            "queries": len(text), "gallery": len(audio), "baseline": _metrics(base),
        }
        if adapter is None:
            return report
        adapted, provenance = _adapt(adapter, text, digest)
        scores, order = _cosine(adapted, audio)
        fitted = _ranks(order, targets)
        if tag_covariance is not None:
            from bench.muq_rerank import load, rerank
            covariance, stamp = load(tag_covariance, provenance)
            reranked = _ranks(rerank(audio, scores, order, covariance), targets)
            report.update(tag_covariance_sha256=stamp, reranked=_metrics(reranked))
    return {
        **report, **provenance, "adapted": _metrics(fitted),
        "change_pp": {f"hit_at_{k}": 100 * (int((fitted <= k).sum()) - int((base <= k).sum())) / len(base)
                      for k in CUTOFFS},
        "mrr_change": float(np.mean(1.0 / fitted - 1.0 / base)),
        "improved_queries": int((fitted < base).sum()),
        "regressed_queries": int((fitted > base).sum()),
        "unchanged_queries": int((fitted == base).sum()),
    }
