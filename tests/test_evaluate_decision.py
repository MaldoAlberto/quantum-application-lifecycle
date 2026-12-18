import copy
import json
from pathlib import Path
import sys
import unittest

from jsonschema import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_decision import evaluate, evaluate_check

EXAMPLE = json.loads((ROOT / "examples" / "asset-split.evidence.json").read_text())


class DecisionTests(unittest.TestCase):
    def doc(self):
        return copy.deepcopy(EXAMPLE)

    def test_retrospective_unknown(self):
        self.assertEqual({h["verdict"] for h in evaluate(self.doc())["horizons"].values()}, {"INCONCLUSIVE"})

    def test_thresholds(self):
        c = {"id": "a", "threshold": 1, "interval": {"lower": 1, "upper": 2},
             "direction": "minimum", "admissible": True, "rationale": "synthetic"}
        self.assertEqual(evaluate_check(c)["status"], "PASS")
        c["direction"] = "maximum"
        self.assertEqual(evaluate_check(c)["status"], "UNKNOWN")
        c["interval"] = {"lower": 2, "upper": 3}
        self.assertEqual(evaluate_check(c)["status"], "FAIL")
        c["interval"] = {"lower": 0, "upper": .9}
        self.assertEqual(evaluate_check(c)["status"], "PASS")
        c["direction"] = "minimum"
        self.assertEqual(evaluate_check(c)["status"], "FAIL")
        c["admissible"] = False
        self.assertEqual(evaluate_check(c)["status"], "UNKNOWN")

    def test_go(self):
        d = self.doc()
        for g in d["horizons"]["today"]["gates"].values():
            for c in g:
                c.update(admissible=True, kind="simulation",
                         interval={"lower": c["threshold"], "upper": c["threshold"]})
        h = evaluate(d)["horizons"]["today"]
        self.assertEqual(h["verdict"], "GO")
        self.assertTrue(h["conditional"])

    def test_projected_evidence_marks_conditional(self):
        d = self.doc()
        d["horizons"]["today"]["basis"] = "measured"
        d["horizons"]["today"]["gates"]["quality"][0]["admissible"] = True
        self.assertTrue(evaluate(d)["horizons"]["today"]["conditional"])

    def test_fail_dominates_unknown(self):
        d = self.doc()
        c = d["horizons"]["today"]["gates"]["quality"][0]
        c["admissible"] = True
        self.assertEqual(evaluate(d)["horizons"]["today"]["verdict"], "NO-GO")

    def test_missing_horizon(self):
        d = self.doc()
        del d["horizons"]["later"]
        with self.assertRaises(ValidationError):
            evaluate(d)

    def test_duplicate_check(self):
        d = self.doc()
        d["horizons"]["today"]["gates"]["quality"] *= 2
        with self.assertRaises(ValueError):
            evaluate(d)

    def test_reversed_interval(self):
        d = self.doc()
        d["horizons"]["today"]["gates"]["quality"][0]["interval"] = {"lower": 2, "upper": 1}
        with self.assertRaises(ValueError):
            evaluate(d)

    def test_missing_cannot_be_admitted(self):
        d = self.doc()
        d["horizons"]["today"]["gates"]["cost"][0]["admissible"] = True
        with self.assertRaises(ValidationError):
            evaluate(d)


if __name__ == "__main__":
    unittest.main()
