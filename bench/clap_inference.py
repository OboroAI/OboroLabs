"""Recompute the CLAP-SBS test from local recordings and two frozen models."""

from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors import safe_open
from transformers import ClapFeatureExtractor, ClapModel, RobertaTokenizerFast

from bench.clap_inputs import BUNDLE_SHA, TestSplit, features, read_split, verify_inputs
from bench.clap_report import compare


def _load(folder: Path, device: str, *, merged: bool):
    model, info = ClapModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=merged, weights_only=True, output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError("Missing or unexpected CLAP parameters")
    tokenizer = RobertaTokenizerFast.from_pretrained(folder, local_files_only=True)
    return model.requires_grad_(False).eval().to(device), tokenizer


def _switch(model, root: Path, parameters: list[str], axis: str) -> None:
    # Each profile supplies a complete replacement for the same set of matrices.
    with safe_open(root / "profiles.safetensors", framework="pt", device="cpu") as source:
        for name in parameters:
            tensor = source.get_tensor(f"{axis}.{name}")
            target = model.get_parameter(name)
            if tensor.shape != target.shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid CLAP specialist tensor")
            target.copy_(tensor)


def _audio(model, mels, ids, batch_size, device, profile, progress):
    bank = {}
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        matrix = torch.from_numpy(np.stack([mels[i] for i in batch])).to(device, dtype=torch.float32)
        vectors = model.get_audio_features(input_features=matrix)
        if not torch.isfinite(vectors).all():
            raise ValueError("Nonfinite CLAP audio embeddings")
        bank.update(zip(batch, vectors.unbind(), strict=True))
        if progress and (len(bank) == len(ids) or start // 250 != len(bank) // 250):
            progress(f"{profile} {len(bank)}/{len(ids)} recordings")
    return bank


def _correct(bank, rows) -> int:
    anchor, positive, negative = (
        torch.stack([bank[uid] for uid in column]) for column in zip(*rows, strict=True)
    )
    margin = (anchor * (positive - negative)).sum(-1)
    if not torch.isfinite(margin).all():
        raise ValueError("Nonfinite CLAP triplet margins")
    return int((margin > 0).sum().item())


def _retrieval(split: TestSplit, queries, gallery, scores) -> dict:
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite CLAP text scores")
    top = scores.topk(min(5, len(gallery)), dim=1).indices.tolist()
    hits = {q for q, indices in zip(queries, top, strict=True)
            if any(gallery[i] in split.positives[q] for i in indices)}

    def counts(group):
        total = len(hits.intersection(group))
        return {"queries": len(group), "hits": total, "text_hit_at_5": total / len(group)}

    return {**counts(queries), "gallery": len(gallery),
            "groups": {name: counts(group) for name, group in split.groups.items() if group}}


def _full(model, tokenizer, split, mels, batch_size, device, profile, progress):
    queries = sorted(split.positives)
    gallery = sorted({uid for items in split.positives.values() for uid in items})
    texts = []
    for start in range(0, len(queries), 64):
        tokens = tokenizer(queries[start:start + 64], padding=True, return_tensors="pt")
        if tokens.input_ids.shape[1] > 77:
            raise ValueError("CLAP captions must fit in 77 tokens")
        texts.append(model.get_text_features(input_ids=tokens.input_ids.to(device),
                                             attention_mask=tokens.attention_mask.to(device)))
    bank = _audio(model, mels, sorted(mels), batch_size, device, profile, progress)
    scores = torch.cat(texts) @ torch.stack([bank[i] for i in gallery]).T
    result = _retrieval(split, queries, gallery, scores)
    axes = {name: _correct(bank, rows) / len(rows) for name, rows in split.axes.items()}
    macro = mean(axes.values())
    return {**result, "axes": axes, "triplet_macro": macro, "score": (result["text_hit_at_5"] + macro) / 2}


@torch.inference_mode()
def evaluate(dataset: Path, base: Path, model: Path, device: str, batch_size: int,
             progress: Callable[[str], None] | None = None) -> dict:
    """Emit the same aggregate format as Improvement Lab without training or reading its cache."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if progress:
        progress("Verifying SBS manifests and model checksums")
    spec, weights = verify_inputs(dataset, base, model)
    split = read_split(dataset)
    axes = [key for key in spec["steps"] if key != "general"]
    if not all(name in split.axes for name in axes):
        raise ValueError("Missing specialist comparisons")
    extractor = ClapFeatureExtractor.from_pretrained(model, local_files_only=True)
    if progress:
        progress(f"Preparing {len(split.clips)} held-out recordings")
    mels = features(dataset, split, extractor)
    counts = {name: len(rows) for name, rows in split.axes.items()}
    result = {
        "split": "test", "selection_split": "validation", "test_used_for_selection": False,
        "bundle": BUNDLE_SHA, "weights": weights, "steps": spec["steps"],
        "clips": len(mels), "pairs": split.pairs, "triplets": sum(counts.values()), "axis_counts": counts,
        "window": "Single centered crop up to 10 seconds, 48 kHz mono with CLAP repeat padding",
        "metric": "Hit@5 per distinct query and strict positive cosine margin per triplet",
        "specialists": {},
    }
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        baseline, tokenizer = _load(base, device, merged=False)
        result["base"] = _full(baseline, tokenizer, split, mels, batch_size, device, "base", progress)
        del baseline
        general, tokenizer = _load(model, device, merged=True)
        result["general"] = _full(general, tokenizer, split, mels, batch_size, device, "general", progress)
        routed = dict(result["general"]["axes"])
        for axis in axes:
            rows = split.axes[axis]
            ids = sorted({uid for row in rows for uid in row})
            _switch(general, model, spec["parameters"], axis)
            bank = _audio(general, mels, ids, batch_size, device, axis, progress)
            correct = _correct(bank, rows)
            routed[axis] = correct / len(rows)
            result["specialists"][axis] = {
                "comparisons": len(rows), "correct": correct, "accuracy": routed[axis],
            }
        result["explicit_profile_macro"] = mean(routed.values())
    finally:
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    compare(result)
    return result
