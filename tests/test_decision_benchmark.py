"""Regression checks for synthetic QALC policy benchmark."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/decision-policy"


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run([sys.executable, str(BENCH / "run_benchmark.py")],
                                text=True, capture_output=True, check=True)
        cls.report = json.loads(result.stdout)

    def test_reproducible_report(self):
        self.assertEqual(self.report, json.loads((BENCH / "results.json").read_text()))

    def test_counts(self):
        self.assertEqual(self.report["unique_scenarios"], 128)
        self.assertEqual(self.report["scenario_replicates"], 1920)
        for result in self.report["overall"].values():
            self.assertEqual(result["total"], 1920)
            self.assertEqual(result["oracle_go"], 240)
            self.assertEqual(result["oracle_no_go"], 1680)
            self.assertEqual(sum(result[k] for k in (
                "correct_go", "correct_no_go", "false_go", "false_no_go",
                "inconclusive_oracle_go", "inconclusive_oracle_no_go")), 1920)
        for size in self.report["per_sample_size"].values():
            self.assertTrue(all(x["total"] == 640 for x in size.values()))

    def test_decision_invariants(self):
        self.assertTrue(all(self.report["invariants"].values()))
        points = self.report["overall"]["complete_point"]
        intervals = self.report["overall"]["qalc_interval"]
        self.assertLessEqual(intervals["false_go"], points["false_go"])
        self.assertLessEqual(intervals["correct_go"], points["correct_go"])
        self.assertLessEqual(intervals["coverage"], points["coverage"])


if __name__ == "__main__":
    unittest.main()
