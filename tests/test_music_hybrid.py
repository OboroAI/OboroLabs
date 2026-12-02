import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Install the music extra to test Hybrid")
class HybridBenchmarkTest(unittest.TestCase):
    def test_grouped_accuracy_and_weight_provenance(self):
        from imagebench.music_hybrid import evaluate_hybrid

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profiles = root / "profiles"
            profiles.mkdir()
            features = profiles / "hybrid_features.npz"
            # One listener judgment has two orientations. Another has one.
            np.savez(features, axis=["overall"] * 3, split=["test"] * 3, group_id=["a", "a", "b"],
                     candidate_count=[2] * 3, preferred_position=[0] * 3, less_preferred_position=[1] * 3,
                     rank_clap=[[1, 2], [1, 2], [2, 1]], rank_mert=[[2, 1], [2, 1], [2, 1]])
            protocol = json.dumps({"rrf_k": 20, "components": ["clap", "mert"]})
            (profiles / "hybrid_protocol.json").write_text(protocol, encoding="utf-8")
            check = hashlib.sha256(features.read_bytes()).hexdigest()
            receipt = {"features_sha256": check, "protocol_sha256": hashlib.sha256(protocol.encode()).hexdigest()}
            (profiles / "hybrid_fit.json").write_text(json.dumps(receipt), encoding="utf-8")
            weights = root / "head.json"
            head = {"format": "oboro.music-rrf.v1", "profile": "hybrid", "axis": "overall", "rrf_k": 20,
                    "features_sha256": check, "weights": {"clap": 2, "mert": 0}}
            weights.write_text(json.dumps(head), encoding="utf-8")
            report = evaluate_hybrid(root, "overall", weights)
            self.assertEqual(report["units"], 2)
            self.assertEqual(report["baseline"]["accuracy"], 0.25)
            self.assertEqual(report["adapted"]["accuracy"], 0.5)
            head["features_sha256"] = "different"
            weights.write_text(json.dumps(head), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different"):
                evaluate_hybrid(root, "overall", weights)
