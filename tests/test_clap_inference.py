"""Small offline checks for the released benchmark's input and scoring rules."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_CLAP = all(importlib.util.find_spec(name) for name in (
    "numpy", "soundfile", "scipy", "torch", "transformers", "safetensors",
))


class ClapCliTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, "-BS", "-m", "bench", *args],
                              cwd=ROOT, capture_output=True, text=True)

    def test_report_has_no_runtime_dependency(self):
        result = self.invoke("clap-report", "examples/clap-sbs/test-results.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["text_hit_at_5"]["general_hits"], 245)
        invalid = self.invoke("clap-report", "examples/config.json")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertNotIn("Traceback", invalid.stderr)
        self.assertFalse(invalid.stdout)

    def test_missing_extra(self):
        result = self.invoke("clap-test", ".", "--base", ".", "--model", ".")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(".[clap]", result.stderr)


@unittest.skipUnless(HAS_CLAP, "Install the clap extra")
class ClapInferenceTests(unittest.TestCase):
    def setUp(self):
        from bench import clap_inference, clap_inputs

        self.runner, self.inputs = clap_inference, clap_inputs
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "profiles").mkdir()
        self.clips = [{"id": uid, "split": "test" if uid != "old" else "train", "sha256": uid}
                      for uid in ("a", "b", "c", "old")]
        self.pairs = [
            {"item_id": "old", "split": "train", "text": "same"},
            {"item_id": "a", "split": "test", "text": "same "},
            {"item_id": "b", "split": "test", "text": "same"},
            {"item_id": "c", "split": "test", "text": "new", "kind": "validated_human_caption"},
        ]
        self.rows = [{"anchor": "a", "positive": "b", "negative": "c", "axis": "overall", "split": "test"}]

    def split(self):
        for filename, rows in (("library.jsonl", self.clips), ("profiles/text_pairs.jsonl", self.pairs),
                               ("profiles/audio_triplets.jsonl", self.rows)):
            (self.root / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return self.inputs.read_split(self.root)

    def test_cli_does_not_disclose_a_missing_input_path(self):
        import contextlib
        import io
        from unittest.mock import patch
        from bench.cli import main

        args = ["bench", "clap-test", str(self.root), "--base", ".", "--model", "."]
        errors = io.StringIO()
        with patch.object(sys, "argv", args), contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            main()
        self.assertIn("cannot read", errors.getvalue())
        self.assertNotIn(str(self.root), errors.getvalue())

    def test_check_pinned_manifests_before_inference(self):
        self.split()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.runner.evaluate(self.root, self.root, self.root, "cpu", 2)
        with self.assertRaisesRegex(ValueError, "Batch size"):
            self.runner.evaluate(self.root, self.root, self.root, "cpu", 0)

    def test_test_only_and_overlapping_caption_groups(self):
        split = self.split()
        self.assertEqual(set(split.clips), {"a", "b", "c"})
        self.assertEqual(split.positives, {"same": {"a", "b"}, "new": {"c"}})
        self.assertEqual(split.pairs, 3)
        self.assertEqual(split.groups, {"new_text": {"new"}, "free_form": {"new"}, "repeated_text": {"same"}})
        self.assertEqual(split.axes, {"overall": [("a", "b", "c")]})

    def test_rejects_split_leakage_and_repeated_triplet_items(self):
        self.clips[-1]["sha256"] = "a"
        with self.assertRaises(ValueError):
            self.split()
        self.clips[-1]["sha256"] = "old"
        for uid in ("old", "a", "missing"):
            self.rows[0]["negative"] = uid
            with self.assertRaises(ValueError):
                self.split()
        self.rows[0]["negative"] = "c"
        self.pairs[1]["item_id"] = "old"
        with self.assertRaises(ValueError):
            self.split()

    def test_audio_progress_only_reports_the_profile_and_counts(self):
        import numpy as np
        from types import SimpleNamespace

        model = SimpleNamespace(get_audio_features=lambda input_features: input_features)
        inputs = {f"private-{i}": np.ones(2, dtype=np.float16) for i in range(251)}
        notices = []
        bank = self.runner._audio(model, inputs, list(inputs), 25, "cpu", "base", notices.append)
        self.assertEqual(list(bank), list(inputs))
        self.assertEqual(notices, ["base 250/251 recordings", "base 251/251 recordings"])

    def test_cli_replay_keeps_progress_out_of_measurements(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        import torch
        from bench.cli import main
        from bench.clap_report import compare

        self.rows[0]["axis"] = "instrument"
        self.split()
        spec = {"steps": {"general": 1, "instrument": 2}, "parameters": []}
        mels = {k: np.array(v, dtype=np.float16) for k, v in zip("abc", [(1, 0), (1, 0), (0, 1)])}

        def tokenizer(texts, **kwargs):
            tokens = torch.ones(len(texts), 2)
            return SimpleNamespace(input_ids=tokens, attention_mask=tokens)

        model = SimpleNamespace(get_audio_features=lambda input_features: input_features,
                                get_text_features=lambda input_ids, attention_mask: input_ids)
        with contextlib.ExitStack() as stack:
            for name, result in [("verify_inputs", (spec, {})), ("features", mels),
                                 ("_load", (model, tokenizer)), ("_switch", None)]:
                stack.enter_context(patch.object(self.runner, name, return_value=result))
            stack.enter_context(patch.object(self.runner.ClapFeatureExtractor, "from_pretrained"))
            args = ["bench", "clap-test", str(self.root), "--base", ".", "--model", ".", "--progress"]
            stack.enter_context(patch.object(sys, "argv", args))
            out, log = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(log):
                main()
            report = compare(json.loads(out.getvalue()))
            self.assertEqual(report["axes"]["instrument"]["routed_correct"], 1)
            for name in ("base", "general", "instrument"):
                self.assertIn(f"{name} 3/3 recordings", log.getvalue())
            self.assertNotIn(str(self.root), out.getvalue() + log.getvalue())

    def test_strict_margin_and_finite_values(self):
        import torch
        a, b = torch.eye(2)
        bank = {"a": a, "b": a, "c": b}
        rows = [("a", "b", "c"), ("a", "c", "b"), ("c", "a", "b")]
        self.assertEqual(self.runner._correct(bank, rows), 1)
        bank["c"] = b * float("nan")
        with self.assertRaises(ValueError):
            self.runner._correct(bank, rows)

    def test_top_five_full_gallery_and_multiple_positives(self):
        import torch
        split = self.split()
        gallery = ["a", "b", "c", "d", "e", "f"]
        scores = torch.tensor([[2., 4., 0., 1., 5., 3.], [0., 1., 2., 3., 4., 5.]])
        result = self.runner._retrieval(split, ["new", "same"], gallery, scores)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["gallery"], 6)
        self.assertEqual(result["groups"]["free_form"]["hits"], 0)
        self.assertEqual(result["groups"]["repeated_text"]["hits"], 1)
        scores[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.runner._retrieval(split, ["new", "same"], gallery, scores)

    def test_local_center_crop_audio_and_checksum(self):
        import numpy as np
        import soundfile as sf

        path = self.root / "sample.wav"
        audio = np.zeros((12 * 48000, 2), dtype=np.float32)
        audio[48000, 1] = 1
        sf.write(path, audio, 48000, subtype="FLOAT")
        record = {"path": path.name, "sha256": self.inputs._digest(path)}
        value = self.inputs._center_crop(self.root.resolve(), record)
        self.assertEqual(value.shape, (480000,))
        self.assertEqual(value[0], 0.5)
        with self.assertRaises(ValueError):
            self.inputs._center_crop(self.root.resolve(), {**record, "sha256": "wrong"})
        with self.assertRaises(ValueError):
            self.inputs._center_crop(self.root.resolve() / "profiles", {**record, "path": "../sample.wav"})

    def test_specialists_replace_weights_instead_of_accumulating(self):
        import torch
        from safetensors.torch import save_file

        model = torch.nn.Linear(2, 1, bias=False).requires_grad_(False)
        values = {name + ".weight": torch.full_like(model.weight, value)
                  for name, value in (("instrument", 1.), ("drum_timbre", 2.))}
        save_file(values, self.root / "profiles.safetensors")
        for axis in ("instrument", "drum_timbre", "instrument"):
            self.runner._switch(model, self.root, ["weight"], axis)
            torch.testing.assert_close(model.weight, values[axis + ".weight"])
