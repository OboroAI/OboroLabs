"""Synthetic CPU fixtures for optional balanced MuQ reranking."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs the NumPy music extra")
class MuqRerankTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from bench import muq, muq_rerank

        self.lab = muq
        self.ranker = muq_rerank
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.train = self.root / "train.npz"
        self.adapter = self.root / "best.npz"
        self.cov = self.root / "tags.npz"
        self.bank = self.root / "synthetic.npz"
        basis = np.eye(12, 512, dtype=np.float32)
        tags = np.stack((basis[0], -basis[0], basis[2], -basis[2]))
        np.savez(self.train, **muq.MODEL, split="train", auxiliary_text=tags)
        self.head = dict(muq.MODEL, kind=muq.KIND, train_sha256=digest(self.train),
                         validation_sha256="b" * 64, step=1, down=basis[0:1].T, up=basis[0:1] * 0)
        np.savez(self.adapter, **self.head)
        ids = np.array([f"synthetic-track-{i}" for i in range(len(basis))])
        query = .8 * basis[0] + .6 * basis[1]
        np.savez(self.bank, **muq.MODEL, split="test", audio=basis, text=query[None, :],
                 audio_ids=ids, target_ids=ids[1:2])

    def command(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", *args], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, timeout=30, text=True)

    def test_opt_in_preserves_original_report(self):
        original = self.lab.evaluate(self.bank, self.adapter)
        self.assertNotIn("reranked", original)
        result = self.command("bench.muq_rerank", self.train, "--adapter", self.adapter, "--output", self.cov)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["adapter_sha256"], digest(self.adapter))
        result = self.command("bench", "muq-test", self.bank, "--adapter", self.adapter,
                              "--tag-covariance", self.cov)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.root), result.stdout)
        self.assertNotIn("synthetic-track", result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual({k: report[k] for k in original}, original)
        self.assertEqual(report["tag_covariance_sha256"], digest(self.cov))
        self.assertEqual(report["adapted"]["hits_at_1"], 0)
        self.assertEqual(report["reranked"]["hits_at_1"], 1)
        self.assertEqual(report["reranked"]["hits_at_5"], report["adapted"]["hits_at_5"])
        with self.assertRaises(FileExistsError):
            self.ranker.export(self.train, self.adapter, self.cov)
        with self.assertRaisesRegex(ValueError, "requires --adapter"):
            self.lab.evaluate(self.bank, tag_covariance=self.cov)

    def test_rejects_mismatched_adapter_and_training_bank(self):
        import numpy as np

        self.ranker.export(self.train, self.adapter, self.cov)
        np.savez(self.adapter, **{**self.head, "step": 2})
        with self.assertRaisesRegex(ValueError, "adapter_sha256"):
            self.lab.evaluate(self.bank, self.adapter, self.cov)
        np.savez(self.adapter, **{**self.head, "train_sha256": "e" * 64})
        with self.assertRaisesRegex(ValueError, "train_sha256"):
            self.lab.evaluate(self.bank, self.adapter, self.cov)
        with self.assertRaisesRegex(ValueError, "train_sha256"):
            self.ranker.export(self.train, self.adapter, self.root / "bad.npz")
        wrong_split = self.root / "wrong.npz"
        np.savez(wrong_split, **self.lab.MODEL, split="validation", auxiliary_text=np.eye(2, 512, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "split"):
            self.ranker.export(wrong_split, self.adapter, self.root / "bad.npz")

    def test_rejects_invalid_matrices_and_provenance(self):
        import numpy as np

        self.ranker.export(self.train, self.adapter, self.cov)
        with np.load(self.cov, allow_pickle=False) as archive:
            valid = dict(archive)
        cov = valid["covariance"]
        asymmetric = cov.copy()
        asymmetric[0, 3] = .01
        indefinite = cov.copy()
        indefinite[0, 2] = indefinite[2, 0] = .75
        for key, value in (("covariance", cov[:5]), ("covariance", cov.astype(object)),
                           ("covariance", cov.astype(np.float32)), ("covariance", cov * np.nan),
                           ("covariance", cov * 2), ("covariance", asymmetric), ("covariance", indefinite),
                           ("covariance", cov * .25), ("kind", "unexpected"), ("revision", "other"),
                           ("train_sha256", "d" * 64), ("adapter_sha256", "e" * 64)):
            with self.subTest(key=key):
                np.savez(self.cov, **{**valid, key: value})
                with self.assertRaises(ValueError):
                    self.lab.evaluate(self.bank, self.adapter, self.cov)

    def test_reference_scores_preserve_membership_and_ignore_other_queries(self):
        import numpy as np

        rng = np.random.default_rng(42)
        tags = self.lab._normalize(rng.normal(size=(11, 512)))
        cov = np.cov(tags, rowvar=False, bias=True)
        for size in (1, 3, 5, 6, 10, 29, 300):
            audio = self.lab._normalize(rng.normal(size=(size, 512)))
            scores = self.lab._normalize(rng.normal(size=(3, 512))) @ audio.T
            order = np.argsort(-scores, axis=1, kind="stable")
            original = order.copy()
            result = self.ranker.rerank(audio, scores, order, cov)
            np.testing.assert_array_equal(original, order)
            np.testing.assert_array_equal(result[:, 5:], original[:, 5:])
            np.testing.assert_array_equal(np.sort(result[:, :5], 1), np.sort(original[:, :5], 1))
            alone = self.ranker.rerank(audio, scores[:1], order[:1], cov)
            np.testing.assert_array_equal(result[0], alone[0])
            if size == 1:
                continue
            for row, head in enumerate(original[:, :5]):
                def adjusted(i):
                    others = [j for j in range(size) if j != i]
                    near = sorted(others, key=lambda j: -(audio[i] @ audio[j]))
                    mean = np.mean([audio[i] @ audio[j] for j in others])
                    local = np.mean([audio[i] @ audio[j] for j in near[:10]])
                    support = scores[row, near[:3]].mean()
                    return scores[row, i] + .5 * (mean - local) + .25 * support - np.std(tags @ audio[i])

                expected = sorted(head, key=adjusted, reverse=True)
                np.testing.assert_array_equal(result[row, :5], expected)
