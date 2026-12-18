"""Ensure the optional methodology does not break existing verdict files."""
import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]


class LegacyVerdictTests(unittest.TestCase):
    def test_existing_verdicts_validate_against_legacy_schema(self):
        schema = json.loads((ROOT / "schema" / "verdict.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        paths = sorted((ROOT / "cases").glob("**/verdict.json"))
        self.assertTrue(paths, "Expected at least one existing verdict")
        for path in paths:
            with self.subTest(path=path):
                validator.validate(json.loads(path.read_text()))

    def test_example_is_reproducible(self):
        import subprocess
        import sys
        command = [sys.executable, str(ROOT / "tools/evaluate_decision.py"),
                   str(ROOT / "examples/asset-split.evidence.json")]
        result = subprocess.run(command, capture_output=True, check=True, text=True)
        self.assertEqual(json.loads(result.stdout), json.loads(
            (ROOT / "examples/asset-split.decision.json").read_text()))


if __name__ == "__main__":
    unittest.main()
