"""Read qualified ThunderLLM replay samples or a Model Improvement Lab export."""

import math
from collections import Counter, defaultdict


SCHEMA = "runtime-measurements-v1"
PLACEMENTS = {"single-v100": "single", "layer": "split"}
PHASES = {"warm", "cold", "long", "holdout"}
DRAFTS = {"no_draft", "parent", "candidate"}
FLAGS = ("same_as_control", "same_as_parent", "empty_final", "repetition")


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid elapsed time")
    return value


def from_stage3(raw):
    cases = {}
    samples = []
    reasons = Counter()
    for row in raw:
        if type(row) is not dict or type(row.get("qualified")) is not bool:
            raise ValueError("Missing or invalid qualification flag")
        if not row["qualified"]:
            reason = (
                "runtime_unverified" if row.get("runtime_qualification") == "missing" else "unqualified"
            )
            reasons[reason] += 1
            continue
        if row.get("runtime_qualification") != "qualified" or row.get("runtime_errors"):
            raise ValueError("Qualified observation has conflicting runtime evidence")
        if row.get("status") != "native_qualified":
            raise ValueError("Qualified observation lacks native measurement evidence")
        if row["phase"] == "replay":
            phase = row["reuse_mode"]
            if phase not in ("warm", "cold"):
                raise ValueError("Unknown replay phase")
            task = (phase, row["trace"], count(row["turn"]))
        elif row["phase"] == "long":
            phase = "long"
            task = (phase, count(row["input_tokens"]), count(row["allocated_context"]), row["kv_type"])
        else:
            raise ValueError("Unknown measurement phase")
        if row["case"] not in PLACEMENTS:
            raise ValueError("Unknown Stage 3 placement")
        timings = row["native_timings"]
        prompt = count(timings["prompt_n"])
        cached = count(timings["cache_n"])
        predicted = count(timings["predicted_n"])
        prefill_ms = duration(timings["prompt_ms"])
        if abs(duration(timings["prompt_per_second"]) * prefill_ms / 1000 - prompt) > 0.05:
            raise ValueError("Invalid native prefill denominator")
        if type(row.get("cache_prompt")) is not bool or (cached and not row["cache_prompt"]):
            raise ValueError("Cached tokens conflict with the prompt cache policy")
        if phase in ("cold", "long") and row["cache_prompt"]:
            raise ValueError("Unexpected prompt reuse in a cold or long measurement")
        if prompt + cached != count(row["input_tokens"]):
            raise ValueError("Native prompt count disagrees with replay input")
        decode_ms = duration(timings["predicted_ms"])
        # ThunderLLM Stage 3 samples the first output token during prefill.
        steps = predicted - 1
        observed = duration(timings["predicted_per_second"]) * decode_ms / 1000
        if steps < 0 or abs(observed - steps) > 0.05:
            raise ValueError("Invalid native decode denominator")
        samples.append(
            dict(
                profile=PLACEMENTS[row["case"]],
                phase=phase,
                case=cases.setdefault(task, len(cases)),
                repeat=count(row["repeat"]),
                prompt_tokens=prompt,
                cached_tokens=cached,
                output_tokens=predicted,
                decode_steps=steps,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                wall_ms=duration(row["wall_seconds"]) * 1000,
            )
        )
    return {
        "schema": SCHEMA,
        "excluded": sum(reasons.values()),
        "excluded_reasons": dict(reasons),
        "samples": samples,
    }


def validate(bundle):
    if (
        type(bundle) is not dict
        or bundle.get("schema") != SCHEMA
        or type(bundle.get("samples")) is not list
    ):
        raise ValueError("Expected a runtime-measurements-v1 bundle or a Stage 3 sample array")
    excluded = count(bundle["excluded"])
    reasons = bundle.get("excluded_reasons", {"unspecified": excluded} if excluded else {})
    if (
        type(reasons) is not dict
        or not reasons.keys() <= {"runtime_unverified", "unqualified", "unspecified"}
        or sum(count(n) for n in reasons.values()) != excluded
    ):
        raise ValueError("Invalid exclusion counts")
    seen = set()
    case_numbers = {}
    clean = []
    for row in bundle["samples"]:
        phase, profile = row["phase"], row["profile"]
        if phase not in PHASES or profile not in (DRAFTS if phase == "holdout" else PLACEMENTS.values()):
            raise ValueError("Unknown phase or profile")
        result = {"phase": phase, "profile": profile}
        for field in (
            "case",
            "repeat",
            "prompt_tokens",
            "cached_tokens",
            "output_tokens",
            "decode_steps",
        ):
            result[field] = count(row[field])
        result["case"] = case_numbers.setdefault(result["case"], len(case_numbers))
        for field in ("prefill_ms", "decode_ms", "wall_ms"):
            result[field] = duration(row[field])
        for field in FLAGS:
            if field in row:
                if type(row[field]) is not bool:
                    raise ValueError("Invalid quality flag")
                result[field] = row[field]
        if (
            result["wall_ms"] <= 0
            or result["output_tokens"] < 1
            or result["output_tokens"] - result["decode_steps"] not in (0, 1)
            or (result["decode_steps"] and not result["decode_ms"])
            or (result["prompt_tokens"] and not result["prefill_ms"])
        ):
            raise ValueError("Inconsistent measurement counts or times")
        key = phase, profile, result["case"], result["repeat"]
        if key in seen:
            raise ValueError("Duplicate observation for a profile, case and repeat")
        seen.add(key)
        clean.append(result)
    if not clean and not excluded:
        raise ValueError("No observations")
    return {"schema": SCHEMA, "excluded": excluded, "excluded_reasons": dict(reasons), "samples": clean}


def read_measurements(payload):
    bundle = from_stage3(payload) if type(payload) is list else payload
    return validate(bundle)


def throughput(tokens, ms):
    return tokens * 1000 / ms if ms else None


def report(bundle):
    groups = defaultdict(dict)
    for row in bundle["samples"]:
        phase = row["phase"]
        # A long-context sweep compares only requests at one input length.
        length = row["prompt_tokens"] + row["cached_tokens"] if phase == "long" else 0
        groups[(phase, length)].setdefault(row["profile"], {})[(row["case"], row["repeat"])] = row
    entries = []
    for (phase, length), profiles in sorted(groups.items()):
        reference = "no_draft" if phase == "holdout" else "single"
        controls = profiles.get(reference, {})
        for profile, cases in sorted(profiles.items()):
            rows = list(cases.values())
            matched = cases.keys() & controls.keys()

            # Cache hits can legitimately differ for the same input. A shorter
            # generation, however, cannot support a fixed-work latency claim.
            def workload(row):
                return row["prompt_tokens"] + row["cached_tokens"], row["output_tokens"]

            keys = {k for k in matched if workload(cases[k]) == workload(controls[k])}
            wall = sum(cases[k]["wall_ms"] for k in keys)
            control_wall = sum(controls[k]["wall_ms"] for k in keys)
            generated = sum(r["output_tokens"] for r in rows)
            entry = dict(
                phase=phase,
                profile=profile,
                reference=reference,
                samples=len(rows),
                input_tokens=length if phase == "long" else None,
                paired_samples=len(keys),
                workload_mismatches=len(matched) - len(keys),
                unpaired_samples=len(cases.keys() ^ controls.keys()),
                paired_wall_change_percent=100 * (wall / control_wall - 1) if control_wall else None,
                prefill_tps=throughput(
                    sum(r["prompt_tokens"] for r in rows), sum(r["prefill_ms"] for r in rows)
                ),
                decode_tps=throughput(
                    sum(r["decode_steps"] for r in rows), sum(r["decode_ms"] for r in rows)
                ),
                wall_tps=throughput(generated, sum(r["wall_ms"] for r in rows)),
            )
            for flag in FLAGS:
                values = [r[flag] for r in rows if flag in r]
                if values:
                    entry[flag] = {"observed": len(values), "true": sum(values)}
            entries.append(entry)
    return {
        "qualified": len(bundle["samples"]),
        "excluded": bundle["excluded"],
        "excluded_reasons": bundle["excluded_reasons"],
        "groups": entries,
    }
