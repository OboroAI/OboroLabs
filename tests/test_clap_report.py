"""Cross-check the held-out CLAP-SBS report without a model or network access."""

import json
from pathlib import Path
import tempfile
import unittest

from bench.clap_report import clap_report, compare


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/clap-sbs/test-results.json"


class ClapReportTests(unittest.TestCase):
    def test_cpu_replay_matches_original(self):
        replay = EXAMPLE.with_name("test-results.cpu.json")
        original = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        recomputed = json.loads(replay.read_text(encoding="utf-8"))
        for key in ("bundle", "weights", "steps", "window", "metric"):
            self.assertEqual(original[key], recomputed[key])
        self.assertEqual(clap_report(EXAMPLE), clap_report(replay))

    def test_reconstructs_counts_unweighted_axes_and_regressions(self):
        report = clap_report(EXAMPLE)
        self.assertEqual((report["clips"], report["pairs"], report["triplets"]), (2535, 2430, 3621))
        self.assertEqual((report["queries"], report["gallery"]), (1659, 2225))
        text = report["text_hit_at_5"]
        self.assertEqual((text["base_hits"], text["general_hits"]), (120, 245))
        self.assertAlmostEqual(text["general_change_pp"], 100 * 125 / 1659)
        self.assertAlmostEqual(report["groups"]["free_form"]["general_change_pp"], -100 * 24 / 506)
        drum = report["axes"]["drum_timbre"]
        self.assertEqual((drum["base_correct"], drum["general_correct"], drum["routed_correct"]), (164, 136, 259))
        self.assertLess(drum["general_change_pp"], 0)
        self.assertGreater(drum["routed_change_pp"], 0)
        self.assertEqual(report["axes"]["genre"]["profile"], "general")
        self.assertEqual(report["axes"]["overall"]["comparisons"], 22)
        macro = report["triplet_macro"]
        self.assertAlmostEqual(macro["base"], 0.46102864)
        self.assertAlmostEqual(macro["general"], 0.60905926)
        self.assertAlmostEqual(macro["routed"], 0.66135665)
        self.assertAlmostEqual(report["score"]["general"], (245 / 1659 + macro["general"]) / 2)

    def test_routing_never_picks_a_winner_using_test_accuracy(self):
        data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        drum = data["specialists"]["drum_timbre"]
        data["explicit_profile_macro"] -= drum["accuracy"] / len(data["axis_counts"])
        drum.update(correct=0, accuracy=0)
        result = compare(data)
        self.assertEqual(result["axes"]["drum_timbre"]["routed_correct"], 0)
        self.assertLess(result["triplet_macro"]["routed"], result["triplet_macro"]["general"])

    def test_all_new_text_and_no_specialists(self):
        data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        for key in ("base", "general"):
            total = {field: data[key][field] for field in ("queries", "hits", "text_hit_at_5")}
            data[key]["groups"] = {"new_text": total}
        data["steps"] = {"general": 1}
        data["specialists"] = {}
        data["explicit_profile_macro"] = data["general"]["triplet_macro"]
        report = compare(data)
        self.assertEqual(report["groups"]["new_text"], report["text_hit_at_5"])
        self.assertEqual(report["triplet_macro"]["routed"], report["triplet_macro"]["general"])

    def test_rejects_mismatched_selection_denominators_and_scores(self):
        for path, invalid in [
            ("split", "validation"), ("selection_split", "test"), ("test_used_for_selection", 0),
            ("clips", 5), ("pairs", 1), ("triplets", 3622), ("axis_counts.melody", True),
            ("base.queries", 1660), ("general.hits", -1), ("general.gallery", 2200),
            ("base.groups.free_form", {"queries": 121, "hits": 121, "text_hit_at_5": 1}),
            ("base.groups.new_text", {"queries": 1421, "hits": 88, "text_hit_at_5": 88 / 1421}),
            ("general.groups.new_text.hits", 0), ("general.groups", []),
            ("general.axes.genre", 0.7), ("base.axes.genre", float("nan")),
            ("specialists.instrument.correct", 562), ("specialists.instrument.comparisons", 700),
            ("steps.instrument", 1.5), ("specialists", {}), ("base.score", 1),
            ("general.triplet_macro", 0.6), ("explicit_profile_macro", float("inf")),
        ]:
            with self.subTest(path=path):
                data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
                target = data
                *keys, field = path.split(".")
                for key in keys:
                    target = target[key]
                target[field] = invalid
                with self.assertRaises(ValueError):
                    compare(data)

    def test_duplicate_keys_are_rejected_and_private_fields_do_not_pass_through(self):
        raw = EXAMPLE.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text('{"split": "test", ' + raw[1:], encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                clap_report(path)
        data = json.loads(raw)
        data["local_path"] = "private-location"
        data["base"]["groups"]["new_text"]["caption"] = "private-query"
        data["specialists"]["instrument"]["sample"] = "private-audio"
        self.assertNotIn("private-", json.dumps(compare(data)))
