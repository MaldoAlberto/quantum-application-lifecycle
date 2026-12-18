"""Evaluate QALC v0.2 decision evidence; does not determine admissibility."""
import argparse
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA = Path(__file__).resolve().parents[1] / "schema" / "decision-evidence.schema.json"
GATES = ("quality", "cost", "feasibility")
HORIZONS = ("today", "near-future", "later")


def evaluate_check(check):
    interval = check["interval"]
    threshold = check["threshold"]
    if not math.isfinite(threshold):
        raise ValueError(f"{check['id']}: non-finite threshold")
    if interval is not None:
        lo, hi = interval["lower"], interval["upper"]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError(f"{check['id']}: invalid interval")
    if not check["admissible"] or interval is None:
        return {"status": "UNKNOWN", "margin": None, "reason": check["rationale"]}
    if check["direction"] == "minimum":
        worst, best = lo - threshold, hi - threshold
    else:
        worst, best = threshold - hi, threshold - lo
    status = "PASS" if worst >= 0 else "FAIL" if best < 0 else "UNKNOWN"
    return {"status": status, "margin": {"lower": worst, "upper": best},
            "reason": check["rationale"]}


def aggregate(statuses):
    if "FAIL" in statuses:
        return "FAIL"
    if statuses and all(s == "PASS" for s in statuses):
        return "PASS"
    return "UNKNOWN"


def evaluate(document):
    Draft202012Validator(json.loads(SCHEMA.read_text())).validate(document)
    result = {"case_id": document["case_id"], "protocol_id": document["protocol_id"],
              "source_revision": document["source_revision"], "intent": document["intent"],
              "horizons": {}}
    for horizon in HORIZONS:
        scenario = document["horizons"][horizon]
        gate_results = {}
        seen = set()
        for gate in GATES:
            checks = {}
            for check in scenario["gates"][gate]:
                cid = check["id"]
                if cid in seen:
                    raise ValueError(f"{horizon}: duplicate check ID {cid}")
                seen.add(cid)
                checks[cid] = {**evaluate_check(check), "metric": check["metric"],
                               "unit": check["unit"], "threshold": check["threshold"],
                               "direction": check["direction"], "evidence_kind": check["kind"],
                               "interval": check["interval"], "admissible": check["admissible"],
                               "source": check["source"]}
            gate_results[gate] = {"status": aggregate([c["status"] for c in checks.values()]),
                                  "checks": checks}
        overall = aggregate([g["status"] for g in gate_results.values()])
        uses_projected_evidence = any(
            c["admissible"] and c["evidence_kind"] in {"simulation", "estimate", "extrapolation"}
            for g in gate_results.values() for c in g["checks"].values()
        )
        result["horizons"][horizon] = {
            "profile": scenario["profile"], "basis": scenario["basis"],
            "conditional": scenario["basis"] != "measured" or uses_projected_evidence,
            "verdict": {"PASS": "GO", "FAIL": "NO-GO", "UNKNOWN": "INCONCLUSIVE"}[overall],
            "gates": gate_results}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = json.dumps(evaluate(json.loads(args.evidence.read_text())), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(out)
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
