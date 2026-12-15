"""Offline SBS scores from synthetic predictions and Aria aggregate checks."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench import sbs
from bench.aria_report import aria_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/aria-sbs/test-results.json"


def cli(*args):
    return subprocess.run([sys.executable, "-m", "bench", *args], cwd=ROOT, text=True, capture_output=True)


class AriaReportTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "measurements.json"

    def test_bundled_results(self):
        result = cli("aria-report", EXAMPLE)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["global"]["Full"]["correct"], 2272)
        self.assertEqual(report["specialist"]["Lite"]["correct"], 2757)
        self.assertAlmostEqual(report["specialist"]["Full"]["macro_accuracy"], 0.74888570586)
        self.assertEqual(report["tags"]["Lite"]["hits_at_5"], 282)
        change = report["captions"]["full_minus_lite"]
        self.assertEqual([change[f"hits_at_{k}"] for k in (1, 5, 10)], [1, 2, -1])

    def test_rejects_bad_coverage_counts_rates_and_ranks(self):
        for path, value in [
            ("run.dataset", "training"), ("run.dataset_revision", ""), ("run.split", "train"),
            ("results.Full.triplets.global.macro_accuracy", 0.5),
            ("results.Lite.triplets.specialist.per_axis.genre.total", 700),
            ("results.Full.triplets.global.per_axis.genre.correct", True),
            ("results.Full.triplets.global.per_axis.instrument.accuracy", 1.0),
            ("results.Full.triplets.global.correct", 3000),
            ("results.Lite.captions.gallery", 2413), ("results.Lite.captions.hits_at_5", 80),
            ("results.Full.tags.hits_at_10", 50), ("results.Full.tags.median_rank", 2),
            ("results.Lite.tags.mrr", 0.001), ("results.Full.captions.mrr", float("nan")),
        ]:
            with self.subTest(path=path):
                data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
                *fields, key = path.split(".")
                for field in fields:
                    data = data[field]
                data[key] = value
                self.file.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    aria_report(self.file)

    def test_no_passthrough_or_duplicate_json_keys(self):
        self.data["results"]["Full"]["captions"]["note"] = "private-query"
        self.data["run"]["operator"] = "private-name"
        self.file.write_text(json.dumps(self.data), encoding="utf-8")
        self.assertNotIn("private-", json.dumps(aria_report(self.file)))
        self.file.write_text('{"run":{}, "run":{}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aria_report(self.file)


class SbsScoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tables = self.root / "jsonl"
        self.pred = self.root / "predictions"
        self.tables.mkdir()
        self.pred.mkdir()
        self.enterContext(patch.object(sbs, "AXES", {"melody": 1, "genre": 2}))
        fixtures = {
            "recordings": [{"id": x, "in_caption_gallery": x != "g"} for x in "abcdefg"],
            "triplets": [{"id": str(i), "axis": axis} for i, axis in enumerate(["melody", "genre", "genre"])],
            "captions": [{"id": "c", "target_id": "f"}],
            "tags": [{"id": "q", "target_ids": ["b", "c"]}],
        }
        digests = {}
        for name, rows in fixtures.items():
            raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
            (self.tables / f"{name}.jsonl").write_bytes(raw)
            digests[name] = hashlib.sha256(raw).hexdigest()
        self.enterContext(patch.object(sbs, "DIGESTS", digests))
        self.audio = [
            {"id": "2", "global": [0, 0], "specialist": [1, 0]},
            {"id": "0", "global": [1, 0], "specialist": [0, 1]},
            {"id": "1", "global": [0, 1], "specialist": [1, 0]},
        ]
        self.write("triplets", self.audio)
        self.write("tags", [{"id": "q", "ranked_ids": list("acgebfd")}])
        self.write("captions", [{"id": "c", "rank": 6, "top5": list("abcde")}])

    def write(self, name, rows):
        (self.pred / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_macros_ties_multitarget_and_full_compact_parity(self):
        result = sbs.score(self.root, self.pred)
        self.assertEqual(result["triplets"]["global"]["correct"], 1)
        self.assertEqual(result["triplets"]["specialist"]["correct"], 2)
        for mode in ("global", "specialist"):
            self.assertEqual(result["triplets"][mode]["macro_accuracy"], 0.5)
        self.assertEqual(result["tags"]["mrr"], 0.5)
        self.assertEqual(result["captions"]["hits_at_5"], 0)
        self.assertEqual(result["captions"]["hits_at_10"], 1)
        self.write("tags", [{"id": "q", "rank": 2, "top5": list("acgeb")}])
        self.write("captions", [{"id": "c", "ranked_ids": list("abcdef")}])
        self.assertEqual(result, sbs.score(self.root, self.pred))

    def test_rejects_duplicate_missing_unknown_and_invalid_predictions(self):
        for rows in [self.audio[:2], self.audio * 2, [], [dict(self.audio[0], id="3"), *self.audio[1:]]]:
            self.write("triplets", rows)
            with self.assertRaises(ValueError):
                sbs.score(self.root, self.pred)
        for pair in [[1, True], [float("inf"), 0], [1], None]:
            self.write("triplets", [dict(self.audio[0], specialist=pair), *self.audio[1:]])
            with self.assertRaises(ValueError):
                sbs.score(self.root, self.pred)

    def test_invalid_gallery_rank_or_inconsistent_top_five(self):
        for row in [
            {"ranked_ids": list("abcdeg")}, {"ranked_ids": list("abcdee")},
            {"ranked_ids": list("abcdef"), "rank": 6}, {"ranked_ids": list("abcde")},
            {"top5": list("abcde"), "rank": 5}, {"top5": list("abcdf"), "rank": 6},
            {"top5": list("aabcd"), "rank": 6}, {"top5": list("fbcde"), "rank": True},
        ]:
            self.write("captions", [dict(row, id="c")])
            with self.assertRaises(ValueError):
                sbs.score(self.root, self.pred)
        self.write("captions", [{"id": "c", "ranked_ids": list("abcdef")}])
        self.write("tags", [{"id": "q", "rank": 7, "top5": list("adefg")}])
        with self.assertRaises(ValueError):
            sbs.score(self.root, self.pred)

    def test_checksum_guard_and_private_cli_error(self):
        (self.tables / "tags.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            sbs.score(self.root, self.pred)
        failure = cli("sbs-score", self.root, self.pred)
        self.assertEqual(failure.returncode, 1)
        self.assertNotIn(str(self.root), failure.stderr)
        self.assertEqual(failure.stdout, "")
