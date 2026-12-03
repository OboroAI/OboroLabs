"""Compatibility checks for the package rename."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_legacy_imports_share_cli_and_result_type(self):
        from imagebench.cli import main
        from imagebench.types.comfy import ImageResult
        from bench import cli
        from bench.types import comfy

        self.assertIs(main, cli.main)
        self.assertIs(ImageResult, comfy.ImageResult)

    def test_legacy_command_produces_same_plan(self):
        def plan(module):
            return subprocess.check_output(
                [sys.executable, "-m", module, "plan", "examples/smoke.config.json"],
                cwd=ROOT,
            )

        self.assertEqual(plan("imagebench"), plan("bench"))
