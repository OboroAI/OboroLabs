"""Private, read-only inputs for the published Oboro CLAP-SBS comparison."""

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.clap_report import AXES
from bench.music import SPLITS, _digest, _rows

# The manifest digests fix the train/validation/test assignment and every audio hash.
SBS_FILES = {
    "library.jsonl": "8ea488ff4155128dc5c5b304237ab8d0b61543f69c8629ff0343b154be2292ef",
    "profiles/text_pairs.jsonl": "eb0f0242139eaad7c9fe66ff83bebce8dae8519af046a60e45032c16d1ea56b8",
    "profiles/audio_triplets.jsonl": "0469c739d9bde25f11c222b5fdd2bdd1fcc1b04186e66aebcd71068a82d3641d",
    "profiles/clap.json": "916cca777ce91aa8875caec84e4c14c42ac2f3071ed2f872781368ebf59b57ac",
}
BASE_FILES = {
    "config.json": "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
    "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
    "tokenizer.json": "77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729",
    "tokenizer_config.json": "377f91458f7729a4574a84c77bdce67dbc3c58c1a345a29bbf8c4eb1307948a3",
    "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
}
BUNDLE_SHA = "bd5d8ce63474c2ab17e24b68ed25f7d1f3d9fad5658ef34866a1bfa9f4a93eb0"


def verify_inputs(dataset: Path, base: Path, model: Path) -> tuple[dict, dict]:
    """Bind the published selection to its exact test split, base and merged weights."""
    for name, expected in SBS_FILES.items():
        if _digest(dataset / name) != expected:
            raise ValueError(f"SBS manifest differs from the benchmark revision: {name}")
    for name, expected in BASE_FILES.items():
        if _digest(base / name) != expected:
            raise ValueError(f"LAION CLAP file differs from the benchmark revision: {name}")
    receipt = model / "sha256.json"
    if _digest(receipt) != BUNDLE_SHA:
        raise ValueError("Expected the published Oboro-CLAP-SBS bundle manifest")
    hashes = json.loads(receipt.read_text(encoding="utf-8"))
    for name in ("config.json", "profiles.json", "model.safetensors", "profiles.safetensors",
                 "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "preprocessor_config.json", "vocab.json", "merges.txt"):
        if _digest(model / name) != hashes[name]:
            raise ValueError(f"CLAP-SBS checksum mismatch: {name}")
    spec = json.loads((model / "profiles.json").read_text(encoding="utf-8"))
    if _digest(base / "pytorch_model.bin") != spec["base_sha256"]:
        raise ValueError("Expected the original LAION CLAP HTSAT unfused weights")
    return spec, {name: sha for name, sha in hashes.items() if name.endswith(".safetensors")}


@dataclass
class TestSplit:
    clips: dict[str, dict]
    positives: dict[str, set[str]]
    groups: dict[str, set[str]]
    axes: dict[str, list[tuple[str, str, str]]]
    pairs: int


def read_split(root: Path) -> TestSplit:
    library, splits = {}, {}
    for item in _rows(root / "library.jsonl"):
        uid, split = item["id"], item["split"]
        if uid in library or split not in SPLITS or splits.setdefault(item["sha256"], split) != split:
            raise ValueError("Repeated ID, unknown split or audio shared across SBS splits")
        library[uid] = item

    positives, earlier, captions = defaultdict(set), set(), set()
    pairs = 0
    for row in _rows(root / "profiles/text_pairs.jsonl"):
        uid, text = row["item_id"], row["text"].strip()
        if not text or uid not in library or library[uid]["split"] != row["split"]:
            raise ValueError("Missing or cross-split SBS text pair")
        if row["split"] != "test":
            earlier.add(text)
            continue
        positives[text].add(uid)
        pairs += 1
        if row.get("kind") == "validated_human_caption":
            captions.add(text)

    axes = defaultdict(list)
    used = {uid for items in positives.values() for uid in items}
    for row in _rows(root / "profiles/audio_triplets.jsonl"):
        ids = row["anchor"], row["positive"], row["negative"]
        if len(set(ids)) != 3 or any(i not in library or library[i]["split"] != row["split"] for i in ids):
            raise ValueError("Missing, repeated or cross-split SBS triplet item")
        if row["split"] == "test":
            if row["axis"] not in AXES:
                raise ValueError("Unknown SBS criterion")
            axes[row["axis"]].append(ids)
            used.update(ids)
    if not axes or not positives:
        raise ValueError("Expected both held-out audio triplets and text pairs")
    groups = {"free_form": captions, "new_text": positives.keys() - earlier,
              "repeated_text": positives.keys() & earlier}
    return TestSplit({i: library[i] for i in sorted(used)}, dict(positives), groups, dict(axes), pairs)


def _center_crop(root: Path, item: dict) -> np.ndarray:
    source = (root / item["path"]).resolve()
    if not source.is_relative_to(root) or not source.is_file() or _digest(source) != item["sha256"]:
        raise ValueError("Missing, external or modified SBS audio file")
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    wave = samples.mean(axis=1)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Empty or nonfinite SBS audio")
    if rate != 48000:
        factor = math.gcd(rate, 48000)
        wave = resample_poly(wave, 48000 // factor, rate // factor)
    start = max(0, (len(wave) - 480000) // 2)
    return wave[start:start + 480000]


def features(root: Path, split: TestSplit, extractor) -> dict[str, np.ndarray]:
    """Reuse the same center crop and float16 log-mel inputs for every profile."""
    if (extractor.sampling_rate, extractor.nb_max_samples, extractor.padding,
            extractor.truncation) != (48000, 480000, "repeatpad", "rand_trunc"):
        raise ValueError("Expected the 48 kHz unfused CLAP preprocessor")
    root = root.resolve()

    def prepare(item):
        audio = _center_crop(root, item)
        value = extractor(audio, sampling_rate=48000, return_tensors="np")["input_features"][0]
        mel = value.astype(np.float16)
        if mel.shape != (1, 1001, 64) or not np.isfinite(mel).all():
            raise ValueError("Invalid CLAP features")
        return mel

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(split.clips, pool.map(prepare, split.clips.values()), strict=True))
