import re
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "examples" / "thunderllm"
api = runpy.run_path(str(ROOT / "report.py"))
load_tables, summarize = api["load_tables"], api["summarize"]


class ThunderTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.tables = load_tables()

    def test_catalog_and_labels(self):
        self.assertEqual({v["study"] for v in self.catalog.values()},
                         set("main placement coding speed vision cache reuse1 reuse2 volta1 volta2".split()))
        label = re.compile(r"[a-zA-Z0-9_+.-]{0,60}")
        forbidden = re.compile(r"GPU-|[a-f0-9]{32}|@|/|\\|\d{4}-\d{2}-\d{2}", re.I)
        for name, rows in self.tables.items():
            for col in rows[0]:
                self.assertNotRegex(col.lower(), r"uuid|pid|unix|monotonic|epoch|sha256|directory")
            for row in rows:
                for value in row.values():
                    self.assertTrue(label.fullmatch(value), name)
                    self.assertIsNone(forbidden.search(value), name)

    def test_interrupted_and_rejected(self):
        t = self.tables
        self.assertEqual(t["reuse1-coverage"][0]["requests"], "0")
        self.assertEqual(len(t["reuse2-requests"]), 24)
        self.assertEqual(len(t["stage2-interrupted-sessions"]), 1)
        self.assertEqual(sum(r["qualified"] == "True" for r in t["stage3-r2-samples"]), 54)
        self.assertEqual(sum(r["complete"] == "False" for r in t["coding-route"]), 2)
        self.assertEqual(sum(r["status"] != "complete" for r in t["cache-profiles"]), 2)
        self.assertEqual(t["volta1-verdict"][0]["accepted_runtime_optimization"], "False")
        self.assertEqual(sum(r["selected"] == "True" for r in t["volta2-v3"]), 22)
        self.assertEqual(sum(r["identical_output"] == "True" for r in t["priorities-dflash-pairs"]), 4)

    def test_paired_percent(self):
        t = self.tables["priorities-dflash-pairs"]
        _, direct = summarize(t, "on_wall_s", "off_wall_s", ["placement"])
        _, published = summarize(t, "wall_pct", group=["placement"])
        for a, b in zip(direct, published, strict=True):
            self.assertEqual(a[:3], b[:3])
            self.assertAlmostEqual(a[3], b[3])
        self.assertEqual(len(direct), 2)

    def test_missing_and_filters(self):
        t = self.tables["cache-profiles"]
        _, rows = summarize(t, "wall_s", filters=[("status", "failed")])
        self.assertEqual(rows, [("failed", 0, 1, None, None, None)])
        with self.assertRaises(ValueError):
            summarize(t, "wall_s", filters=[("status", "unknown")])
        with self.assertRaises(ValueError):
            summarize(t, "missing")
        with self.assertRaises(ValueError):
            summarize([{"x": "2", "base": "0"}], "x", "base")

    def test_altered_table(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "tables"
            shutil.copytree(ROOT, directory)
            (directory / "data" / "coding-route.csv").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_tables(directory)
