"""Replay conversion, privacy, qualification and matched timing statistics."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from imagebench.llm import read_measurements, report


def sample(case, wall):
    return dict(
        qualified=True,
        runtime_qualification="qualified",
        status="native_qualified",
        phase="replay",
        reuse_mode="warm",
        turn=0,
        repeat=0,
        trace="private-task",
        case=case,
        input_tokens=20,
        cache_prompt=True,
        wall_seconds=wall,
        runtime_directory="private-location",
        native_timings=dict(
            cache_n=4,
            prompt_n=16,
            prompt_ms=40,
            prompt_per_second=400,
            predicted_n=9,
            predicted_ms=80,
            predicted_per_second=100,
        ),
    )


class LlmTests(unittest.TestCase):
    def test_stage3_cli_export_and_report_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.json"
            raw = [sample("single-v100", 0.2), sample("layer", 0.25), {"qualified": False}]
            path.write_text(json.dumps(raw))
            command = [sys.executable, "-m", "imagebench"]
            public = subprocess.check_output([*command, "llm-export", str(path)], text=True)
            self.assertNotIn("private-", public)
            path.write_text(public)
            stats = json.loads(subprocess.check_output([*command, "llm-report", str(path)], text=True))
        self.assertEqual((stats["qualified"], stats["excluded"]), (2, 1))
        split = next(group for group in stats["groups"] if group["profile"] == "split")
        self.assertEqual(split["decode_tps"], 100)
        self.assertEqual(split["prefill_tps"], 400)
        self.assertEqual(split["paired_wall_change_percent"], 25)
        self.assertEqual(split["wall_tps"], 36)

    def test_duplicate_invalid_denominator_and_wrong_input(self):
        raw = sample("layer", 0.2)
        with self.assertRaises(ValueError):
            read_measurements([raw, raw])
        with self.assertRaises(ValueError):
            read_measurements([dict(raw, input_tokens=8)])
        raw["native_timings"]["predicted_per_second"] = 8
        with self.assertRaises(ValueError):
            read_measurements([raw])

    def test_intersection_and_zero_coverage_remain_visible(self):
        raw = [sample("single-v100", 0.2), dict(sample("layer", 0.25), repeat=1)]
        group = report(read_measurements(raw))["groups"][1]
        self.assertEqual(group["paired_samples"], 0)
        self.assertEqual(group["unpaired_samples"], 2)
        self.assertIsNone(group["paired_wall_change_percent"])

    def test_portable_bundle_uses_only_public_fields(self):
        bundle = read_measurements([sample("layer", 0.2)])
        row = dict(
            bundle["samples"][0],
            phase="holdout",
            profile="candidate",
            repetition=True,
            same_as_control=False,
            prefix="private-data",
            case=987654321,
        )
        bundle["samples"] = [row]
        clean = read_measurements(bundle)
        self.assertNotIn("prefix", clean["samples"][0])
        self.assertEqual(clean["samples"][0]["case"], 0)
        group = report(clean)["groups"][0]
        self.assertEqual(group["repetition"], {"observed": 1, "true": 1})
        self.assertEqual(group["same_as_control"], {"observed": 1, "true": 0})

    def test_conflicting_native_evidence_is_rejected(self):
        raw = sample("layer", 0.2)
        for changes in (
            {"qualified": "true"},
            {"runtime_qualification": "missing"},
            {"runtime_errors": ["failure"]},
            {"cache_prompt": False},
        ):
            with self.assertRaises(ValueError):
                read_measurements([dict(raw, **changes)])
        raw["native_timings"]["prompt_per_second"] = 25
        with self.assertRaisesRegex(ValueError, "prefill"):
            read_measurements([raw])

    def test_all_excluded_keeps_counts_and_discards_free_text(self):
        raw = [
            {"qualified": False, "runtime_qualification": "missing"},
            {"qualified": False, "runtime_qualification": "private-value"},
        ]
        stats = report(read_measurements(raw))
        self.assertEqual(stats["qualified"], 0)
        self.assertEqual(stats["excluded_reasons"], {"runtime_unverified": 1, "unqualified": 1})
        self.assertEqual(stats["groups"], [])
        self.assertNotIn("private-value", json.dumps(stats))

    def test_unequal_workloads_never_get_a_paired_speed_change(self):
        bundle = read_measurements([sample("single-v100", 0.2), sample("layer", 0.2)])
        split = bundle["samples"][1]
        split["cached_tokens"] += 1
        stats = report(read_measurements(bundle))["groups"][1]
        self.assertEqual(stats["workload_mismatches"], 1)
        self.assertEqual(stats["paired_samples"], 0)
        self.assertIsNone(stats["paired_wall_change_percent"])

    def test_error_output_omits_local_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sensitive-filename"
            result = subprocess.run(
                [sys.executable, "-m", "imagebench", "llm-export", str(path)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(str(path), result.stderr)
            self.assertEqual(result.stdout, "")

    def test_published_measurements_reproduce_qualified_pairs(self):
        path = Path(__file__).resolve().parents[1] / "examples/runtime-measurements.json"
        public = json.loads(path.read_text())
        self.assertEqual(public, read_measurements(public))
        stats = report(public)
        self.assertEqual(stats["qualified"], 54)
        self.assertEqual(stats["excluded_reasons"], {"runtime_unverified": 1})
        pairs = [g for g in stats["groups"] if g["profile"] == "split"]
        self.assertEqual(sum(g["paired_samples"] for g in pairs), 27)
        self.assertTrue(all(g["workload_mismatches"] == 0 for g in pairs))
        self.assertEqual(
            sorted(g["input_tokens"] for g in pairs if g["phase"] == "long"), [32768, 65536, 98304]
        )
