"""Exercise the local bank format through the public music-test command."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Install the music extra to test embedding banks")
class MusicBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        banks = self.root / "encoder_bank"
        profiles = self.root / "profiles"
        banks.mkdir()
        profiles.mkdir()
        self.bank = banks / "custom.npz"
        self.items = self.root / "items.jsonl"
        self.rows = self.root / "triplets.jsonl"
        self.weights = self.root / "weights.json"
        profile = {"id": "orthogonal-fixture", "revision": "1", "dimension": 3}
        (profiles / "custom.json").write_text(json.dumps(profile), encoding="utf-8")
        self.ids = ["a", "p", "n", "x", "y", "z"]
        self.raw = np.vstack((np.eye(3), np.eye(3)))
        np.savez(self.bank, ids=self.ids, vectors=self.raw)
        self.write_rows(self.items, [{"id": name, "split": "test" if i < 3 else "train"}
                                     for i, name in enumerate(self.ids)])
        self.test_row = {"axis": "melody", "split": "test", "anchor": "a", "positive": "p", "negative": "n"}
        train_row = dict(self.test_row, split="train", anchor="x", positive="y", negative="z")
        overall = dict(self.test_row, axis="overall", comparison_id="choice-1")
        self.write_rows(self.rows, [self.test_row, train_row, overall, dict(overall, anchor="p", positive="a")])

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def write_head(self, axis="melody", **changes):
        head = {"format": "oboro.music-metric.v1", "profile": "custom", "axis": axis,
                "encoder": "orthogonal-fixture", "encoder_revision": "1", "weights": [0, 0, 3]}
        for field, path in (("bank", self.bank), ("triplets", self.rows), ("items", self.items)):
            head[field + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.weights.write_text(json.dumps(head | changes), encoding="utf-8")

    def command(self, axis="melody", weighted=False, error=None):
        args = [sys.executable, "-m", "imagebench", "music-test", str(self.root), "--profile", "custom", "--axis", axis]
        if weighted:
            args += ["--weights", str(self.weights)]
        result = subprocess.run(args, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        if error:
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

    def test_test_split_and_weighted_distance(self):
        self.write_head()
        report = self.command(weighted=True)
        self.assertEqual((report["rows"], report["units"]), (1, 1))
        self.assertEqual(report["baseline"]["accuracy"], .5)
        self.assertEqual(report["adapted"]["accuracy"], 1)
        self.assertEqual(report["improved_units"], 1)
        self.assertEqual(report["change_percentage_points"], 50)
        self.assertNotIn("adapted", self.command())

    def test_overall_counts_one_judgment_per_comparison_id(self):
        self.write_head("overall")
        report = self.command("overall", weighted=True)
        self.assertEqual((report["rows"], report["units"]), (2, 1))
        self.assertAlmostEqual(report["baseline"]["accuracy"], 1 / 3)
        self.assertEqual(report["adapted"]["wins"], 1)

    def test_rejects_mismatched_labels_or_head(self):
        self.write_head(bank_sha256="mismatch")
        self.command(weighted=True, error="bank_sha256")
        self.write_head()
        self.command("overall", weighted=True, error="axis differs")
        self.write_rows(self.rows, [dict(self.test_row, positive="x")])
        self.command(error="cross-split")
        self.command(weighted=True, error="triplets_sha256")

    def test_rejects_invalid_bank_or_missing_test_examples(self):
        self.command("genre", error="No test triplets")
        np.savez(self.bank, ids=self.ids, vectors=self.raw * 0)
        self.command(error="zero-norm")
