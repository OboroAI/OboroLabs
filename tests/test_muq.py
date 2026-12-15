"""Offline replay of a MuQ residual adapter, with deterministic synthetic embeddings."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    from bench.muq import evaluate
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None

ROOT = Path(__file__).resolve().parents[1]


class MuqDependencyTests(unittest.TestCase):
    def test_missing_numpy(self):
        run = subprocess.run([sys.executable, "-BS", "-m", "bench", "muq-test", "example.npz"],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 1)
        self.assertIn(".[music]", run.stderr)
        self.assertNotIn("Traceback", run.stderr)


@unittest.skipIf(np is None, "Install the music extra to test MuQ embeddings")
class MuqReplayTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bank = root / "test.npz"
        self.adapter = root / "best.npz"
        metadata = {
            "model": "OpenMuQ/MuQ-MuLan-large",
            "revision": "2e01c796b71dca71b45251384c04cd7b237c9020",
            "protocol": "sbs-caption-v1",
        }
        basis = np.eye(12, 512, dtype=np.float32)
        ids = np.array([f"private-track-{12-i:02d}" for i in range(12)])
        self.data = {
            **metadata, "split": "test", "audio": basis * 3, "text": basis[[0, 0, 11, 0, 10]] * 2,
            "audio_ids": ids, "target_ids": ids[[11, 0, 11, 4, 9]],
        }
        self.head = {
            **metadata, "kind": "muq-text-residual-v1", "train_sha256": "a" * 64, "validation_sha256": "b" * 64,
            "step": 25, "down": basis[[0]].T, "up": basis[[11]] - basis[[0]],
        }
        np.savez(self.bank, **self.data)
        np.savez_compressed(self.adapter, **self.head)

    def cli(self):
        return subprocess.run([sys.executable, "-m", "bench", "muq-test", self.bank, "--adapter", self.adapter],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def test_ranks_with_ties_and_repeated_targets(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertNotIn("private-track", result.stdout)
        self.assertNotIn(str(self.bank.parent), result.stdout)
        self.assertEqual(report["bank_sha256"], hashlib.sha256(self.bank.read_bytes()).hexdigest())
        self.assertEqual(report["adapter_sha256"], hashlib.sha256(self.adapter.read_bytes()).hexdigest())
        self.assertEqual((report["gallery"], report["queries"], report["step"], report["rank"]), (12, 5, 25, 1))
        # Ties use bank order, deliberately the reverse of lexical order.
        for key, ranks in (("baseline", [12, 1, 1, 5, 11]), ("adapted", [1, 2, 1, 6, 11])):
            for k in (1, 5, 10):
                hits = sum(rank <= k for rank in ranks)
                self.assertEqual(report[key][f"hits_at_{k}"], hits)
                self.assertEqual(report[key][f"hit_at_{k}"], hits / 5)
            self.assertAlmostEqual(report[key]["mrr"], sum(1 / rank for rank in ranks) / 5)
        self.assertEqual(report["change_pp"], {"hit_at_1": 0, "hit_at_5": 0, "hit_at_10": 20})
        self.assertAlmostEqual(report["mrr_change"], report["adapted"]["mrr"] - report["baseline"]["mrr"])
        self.assertEqual((report["improved_queries"], report["regressed_queries"], report["unchanged_queries"]),
                         (1, 2, 2))
        plain = evaluate(self.bank)
        self.assertEqual(plain["baseline"], report["baseline"])
        self.assertNotIn("adapted", plain)

    def test_step_zero_and_audio_normalization(self):
        # The second recording has a larger unnormalized dot product.
        audio = self.data["audio"].copy()
        audio[1, 0] = 4
        np.savez(self.bank, **{**self.data, "audio": audio})
        np.savez(self.adapter, **{**self.head, "step": 0, "up": self.head["up"] * 0})
        report = evaluate(self.bank, self.adapter)
        self.assertEqual(report["baseline"]["hits_at_1"], 2)
        self.assertEqual(report["step"], 0)
        self.assertEqual(report["adapted"], report["baseline"])
        self.assertEqual(report["unchanged_queries"], 5)

    def test_rejects_bad_inputs(self):
        for key, value in (
            ("model", "other"), ("protocol", "other"), ("split", "validation"), ("revision", ["bad"]),
            ("audio_ids", ["repeated"] * 12), ("target_ids", ["absent"] * 5), ("audio_ids", ["short"]),
            ("text", self.data["text"].astype(object)), ("text", self.data["text"].astype(np.float64)),
            ("text", self.data["text"][:, :-1]), ("text", self.data["text"][:0]),
            ("audio", self.data["audio"] * 0), ("audio", np.full((12, 512), np.nan, np.float32)),
        ):
            with self.subTest(key=key):
                np.savez(self.bank, **{**self.data, key: value})
                with self.assertRaises(ValueError):
                    evaluate(self.bank)

    def test_rejects_mismatched_adapter_and_invalid_projection(self):
        for key, value in (
            ("model", "other"), ("kind", "other"), ("revision", "other"), ("protocol", "other"),
            ("step", -1), ("step", True), ("step", [0]), ("train_sha256", "private"),
            ("train_sha256", hashlib.sha256(self.bank.read_bytes()).hexdigest()),
            ("validation_sha256", self.head["train_sha256"]), ("down", self.head["down"][:-1]),
            ("up", np.ones((2, 512), np.float32)), ("down", np.full((512, 1), np.inf, np.float32)),
            ("up", -self.head["down"].T),  # Zero residual output for the first query.
        ):
            with self.subTest(key=key):
                np.savez(self.adapter, **{**self.head, key: value})
                with self.assertRaises(ValueError):
                    evaluate(self.bank, self.adapter)

    def test_cli_errors_do_not_expose_ids_or_local_paths(self):
        self.data["target_ids"][0] = "private-track-99"
        np.savez(self.bank, **self.data)
        for state in ("unknown target", "truncated archive", "missing file"):
            with self.subTest(state=state):
                if state == "truncated archive":
                    self.bank.write_bytes(self.bank.read_bytes()[:150])
                elif state == "missing file":
                    self.bank.unlink()
                result = self.cli()
                self.assertEqual(result.returncode, 1)
                self.assertFalse(result.stdout)
                self.assertNotIn("Traceback", result.stderr)
                self.assertNotIn("private-track", result.stderr)
                self.assertNotIn(str(self.bank.parent), result.stderr)
