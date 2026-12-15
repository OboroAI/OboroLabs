"""Optional local MuQ reranking and training tag covariance export."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.muq import DIM, KIND, MODEL, _matrix, _normalize, _read

STAT_KIND = "muq-tag-covariance-v1"


def _check(cov: np.ndarray) -> None:
    # A population covariance of unit vectors is positive semidefinite
    # and has trace at most one, allowing for float32 input normalization.
    if (cov.dtype != np.float64 or cov.shape != (DIM, DIM) or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T, atol=1e-12, rtol=0)
            or not 0 < np.trace(cov) <= 1.00001 or np.abs(cov).max() > 1.00001
            or np.linalg.eigvalsh(cov).min() < -1e-10):
        raise ValueError("Invalid MuQ tag covariance matrix")


def export(train: Path, adapter: Path, output: Path) -> dict:
    data, train_sha = _read(train, {**MODEL, "split": "train"}, ("auxiliary_text",))
    _, adapter_sha = _read(adapter, {**MODEL, "kind": KIND, "train_sha256": train_sha}, ())
    # Repeat normalization on the bank's unit rows to match the offline scorer.
    tags = _normalize(_normalize(_matrix(data, "auxiliary_text", DIM))).astype(np.float64)
    tags -= tags.mean(axis=0)
    # Some BLAS backends flag finite products. Validate the matrix directly.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cov = (tags.T @ tags) / len(tags)
    _check(cov)
    metadata = {**MODEL, "kind": STAT_KIND, "train_sha256": train_sha, "adapter_sha256": adapter_sha,
                "covariance_sha256": hashlib.sha256(cov.tobytes()).hexdigest()}
    with output.open("xb") as stream:
        np.savez(stream, **metadata, covariance=cov)
    return metadata


def load(path: Path, adapter: dict) -> tuple[np.ndarray, str]:
    identity = {**MODEL, "kind": STAT_KIND, "train_sha256": adapter["train_sha256"],
                "adapter_sha256": adapter["adapter_sha256"]}
    data, digest = _read(path, identity, ("covariance", "covariance_sha256"))
    cov = data["covariance"]
    _check(cov)
    stamp = data["covariance_sha256"]
    if stamp.shape != () or stamp.dtype.kind != "U" or stamp.item() != hashlib.sha256(cov.tobytes()).hexdigest():
        raise ValueError("MuQ tag covariance checksum mismatch")
    return cov, digest


def rerank(audio: np.ndarray, scores: np.ndarray, order: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Reorder each cosine top five using that query, the gallery and training covariance."""
    if len(audio) < 2:
        return order
    result = order.copy()
    for row, head in enumerate(order[:, :5]):
        vectors = audio[head]
        similarity = vectors @ audio.T
        similarity[np.arange(len(head)), head] = -np.inf
        close = np.argsort(-similarity, axis=1, kind="stable")[:, :min(10, len(audio) - 1)]
        peak = np.take_along_axis(similarity, close, axis=1).mean(1, dtype=np.float64)
        similarity[np.arange(len(head)), head] = 0.
        center = similarity.sum(1, dtype=np.float64) / (len(audio) - 1)
        support = scores[row, close[:, :3]].mean(1, dtype=np.float64)
        variance = ((vectors @ cov) * vectors).sum(axis=1)
        local = scores[row, head] + .5 * (center - peak) + .25 * support - np.sqrt(np.maximum(variance, 0.))
        if not np.isfinite(local).all():
            raise ValueError("Invalid reranked MuQ scores")
        result[row, :len(head)] = head[np.argsort(-local, kind="stable")]
    return result


def main():
    parser = argparse.ArgumentParser(description="Export train-only MuQ tag covariance for one adapter.")
    parser.add_argument("train", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New tag covariance NPZ file.")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.train, args.adapter, args.output), indent=2))
    except FileExistsError:
        parser.exit(1, "Choose a new MuQ covariance file.\n")
    except OSError:
        parser.exit(1, "Cannot read MuQ inputs or write the covariance file.\n")
    except (ValueError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
