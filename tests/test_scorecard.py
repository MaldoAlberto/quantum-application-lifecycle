import copy
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import scorecard


class ScorecardTests(unittest.TestCase):
    def test_file_is_up_to_date(self):
        self.assertEqual((ROOT / "SCORECARD.md").read_text(encoding="utf-8"), scorecard.render())

    def test_sectors_file_is_up_to_date(self):
        text = (ROOT / "SECTORS.md").read_text(encoding="utf-8")
        self.assertEqual(text, scorecard.sectors(text))

    def test_every_case_says_what_it_needs(self):
        blockers = {"Quality", "Size", "Simulable", "Noise", "Time and cost", "Data"}
        for f in scorecard.CASES:
            r = f()
            self.assertIn(r["blocker"], blockers)
            self.assertTrue(r["sector"] and r["closer"] and r["not_enough"] and r["still_needs"])

    def test_every_case_answers_the_five_questions(self):
        for f in scorecard.CASES:
            r = f()
            self.assertEqual(len(r["card"]), len(scorecard.QUESTIONS))
            self.assertTrue(r["hard_part"] and all(r["card"]))
            self.assertIn("Next experiment:", r["card"][-1])
            self.assertIn("Evidence:", r["card"][3])

    def test_issue_forms_linked_from_sectors_exist(self):
        names = re.findall(r"template=([\w-]+\.yml)", (ROOT / "SECTORS.md").read_text(encoding="utf-8"))
        self.assertEqual(len(names), 2)
        for name in names:
            self.assertTrue((ROOT / ".github" / "ISSUE_TEMPLATE" / name).exists(), name)

    def test_every_case_is_listed(self):
        found = {p.parent.relative_to(ROOT / "cases").as_posix() for p in (ROOT / "cases").glob("*/*/verdict.json")}
        self.assertEqual({f()["case"] for f in scorecard.CASES}, found)

    def test_margin_is_quantum_minus_control(self):
        for f in scorecard.CASES:
            r = f()
            self.assertAlmostEqual(r["margin"], r["quantum"] - r["control"], places=9)

    def test_a_go_is_not_possible_without_the_quality_margin(self):
        for f in scorecard.CASES:
            r = f()
            verdict = scorecard.load(f"cases/{r['case']}/verdict.json")["horizons"][0]["verdict"]
            if verdict != "NO-GO":
                self.assertGreater(r["margin"], 0)
                self.assertGreaterEqual(r["wins"], r["needed"])

    def test_ladder_agrees_with_the_scorecard(self):
        for f in scorecard.CASES:
            r = f()
            self.assertEqual(len(r["steps"]), len(scorecard.STEPS))
            self.assertEqual(r["steps"][2][0], r["margin"] > 0 and r["wins"] >= r["needed"])

    def test_steps_are_counted_in_a_row(self):
        for oks, expected in (((True, True, False, True), 2), ((False, True), 0), ((True, None, True), 1), ((True, True), 2)):
            self.assertEqual(scorecard.reached([(ok, "") for ok in oks]), expected)

    def test_tie(self):
        self.assertTrue(scorecard.is_tie([0.01, -0.01, 0.02, -0.021]))
        self.assertFalse(scorecard.is_tie([0.10, 0.11, 0.09, 0.10]))

    def test_compare_detects_changes(self):
        old = json.loads((ROOT / "cases/optimization/asset-split/verdict.json").read_text(encoding="utf-8"))
        failed = lambda new: [n for n, ok in scorecard.compare(new, old) if not ok]
        self.assertEqual(failed(old), [])
        i = next(i for i, x in enumerate(old["layers"]) if isinstance(x["value"], float) and x["value"])
        for factor, expected in ((1.05, 0), (1.5, 1)):
            new = copy.deepcopy(old)
            new["layers"][i]["value"] *= factor
            self.assertEqual(len(failed(new)), expected)
        new = copy.deepcopy(old)
        new["horizons"][0]["verdict"] = "GO"
        self.assertEqual(failed(new), ["verdicts"])


if __name__ == "__main__":
    unittest.main()
