"""Recompute paired CLAP-SBS metrics from Improvement Lab's held-out counts."""

import json
from pathlib import Path
from statistics import mean

# Only public benchmark labels are carried from the source into the report.
AXES = {
    "drum_rhythm", "drum_timbre", "genre", "instrument", "kick_pattern", "kick_timbre",
    "melody", "overall", "perceived_tempo", "vocals", "mood_valence", "mood_arousal",
}
GROUPS = {"new_text", "repeated_text", "free_form"}


def _count(value: int, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid CLAP count")
    return value


def _check_rate(value: float, expected: float) -> None:
    # The original evaluator takes means of float32 tensors for the audio axes.
    if type(value) not in (int, float) or not 0 <= value <= 1 or abs(value - expected) > 1e-7:
        raise ValueError("CLAP rate disagrees with the counts")


def _metric(base: float, general: float, routed: float | None = None) -> dict:
    result = {"base": base, "general": general, "general_change_pp": (general - base) * 100}
    if routed is not None:
        result.update(routed=routed, routed_change_pp=(routed - base) * 100)
    return result


def _text(base: dict, general: dict) -> dict:
    size = _count(base["queries"])
    if size != _count(general["queries"]):
        raise ValueError("CLAP text query counts differ")
    hits = []
    for model in (base, general):
        count = _count(model["hits"], 0)
        if count > size:
            raise ValueError("Too many CLAP text hits")
        _check_rate(model["text_hit_at_5"], count / size)
        hits.append(count)
    return {
        "queries": size, "base_hits": hits[0], "general_hits": hits[1],
        **_metric(hits[0] / size, hits[1] / size),
    }


def _groups(base: dict, general: dict) -> dict:
    if not base["groups"].keys() <= GROUPS or base["groups"].keys() != general["groups"].keys():
        raise ValueError("CLAP query groups are unknown or mismatched")
    groups = {name: _text(row, general["groups"][name]) for name, row in base["groups"].items()}
    # Free-form captions overlap the new/repeated partition and must not be added.
    for model in (base, general):
        free = model["groups"].get("free_form")
        if free and (free["hits"] > model["hits"] or
                     free["queries"] - free["hits"] > model["queries"] - model["hits"]):
            raise ValueError("Free-form counts exceed the CLAP totals")
        for field in ("queries", "hits"):
            total = sum(row[field] for name, row in model["groups"].items() if name != "free_form")
            if total != model[field]:
                raise ValueError("New and repeated captions must partition the queried text")
    return groups


def _correct(rate: float, size: int) -> int:
    # Improvement Lab exports rates, not numerators, for the two full models.
    if type(rate) not in (float, int) or not 0 <= rate <= 1:
        raise ValueError("Invalid CLAP triplet accuracy")
    correct = round(rate * size)
    _check_rate(rate, correct / size)
    return correct


def _axis(name: str, size: int, data: dict) -> dict:
    base, general = (_correct(data[key]["axes"][name], size) for key in ("base", "general"))
    routed, profile = general, "general"
    if name in data["specialists"]:
        # Routing follows the requested axis even if its specialist loses on test.
        profile = name
        row = data["specialists"][name]
        routed = _count(row["correct"], 0)
        if _count(row["comparisons"]) != size or routed > size:
            raise ValueError("Invalid specialist counts")
        _check_rate(row["accuracy"], routed / size)
    return {
        "comparisons": size, "profile": profile, "base_correct": base,
        "general_correct": general, "routed_correct": routed,
        **_metric(base / size, general / size, routed / size),
    }


def _compare(data: dict) -> dict:
    if (data["split"] != "test" or data["selection_split"] != "validation"
            or data["test_used_for_selection"] is not False):
        raise ValueError("CLAP requires a held-out test split and validation-only selection")
    base, general = data["base"], data["general"]
    clips, pairs, triplets = (_count(data[key]) for key in ("clips", "pairs", "triplets"))
    gallery = _count(base["gallery"])
    text = _text(base, general)
    if (gallery != _count(general["gallery"]) or gallery > min(clips, pairs)
            or text["queries"] > pairs or not 3 <= clips <= gallery + 3 * triplets):
        raise ValueError("Invalid CLAP gallery or query coverage")
    counts = data["axis_counts"]
    if (not counts or not counts.keys() <= AXES or not data["specialists"].keys() <= counts.keys()
            or sum(_count(value) for value in counts.values()) != triplets):
        raise ValueError("Invalid CLAP axes or triplet counts")
    if "steps" in data:
        if data["steps"].keys() != {"general", *data["specialists"]}:
            raise ValueError("Selected profiles and measured specialists differ")
        for step in data["steps"].values():
            _count(step, 0)
    if base["axes"].keys() != counts.keys() or general["axes"].keys() != counts.keys():
        raise ValueError("CLAP triplet axes differ")
    axes = {name: _axis(name, size, data) for name, size in counts.items()}
    macro = _metric(*(mean(row[key] for row in axes.values()) for key in ("base", "general", "routed")))
    score = _metric(*((text[key] + macro[key]) / 2 for key in ("base", "general")))
    for key in ("base", "general"):
        _check_rate(data[key]["triplet_macro"], macro[key])
        _check_rate(data[key]["score"], score[key])
    _check_rate(data["explicit_profile_macro"], macro["routed"])
    return {
        "split": "test", "clips": clips, "pairs": pairs, "triplets": triplets,
        "gallery": gallery, "queries": text["queries"], "score": score,
        "text_hit_at_5": text, "groups": _groups(base, general), "triplet_macro": macro, "axes": axes,
    }


def compare(data: dict) -> dict:
    """Check that the reported measurements describe compatible denominators."""
    try:
        return _compare(data)
    except (AttributeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError("Malformed CLAP test measurements") from error


def _unique_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in CLAP measurements")
    return result


def clap_report(path: Path) -> dict:
    """Read an offline test-results.json without importing a model runtime."""
    return compare(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object))
