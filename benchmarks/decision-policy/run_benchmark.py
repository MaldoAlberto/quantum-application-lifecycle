"""QALC synthetic controlled decision-policy comparison. No QPU calls."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_decision import aggregate, evaluate, evaluate_check

HERE = Path(__file__).resolve().parent
PAIRS = ((.75, .65), (.79, .78), (.85, .65), (.85, .78),
         (.85, .82), (.95, .82), (.95, .93), (.99, .98))
TIMES = (.65, .97, 1.03, 1.35)
RESOURCES = (.70, .98, 1.02, 1.30)
SIZES = (32, 128, 512)
SEEDS = (7, 19, 41, 73, 101)
Z = 2.241402727
POLICIES = ("ideal_only", "physical_quality", "quality_time", "complete_point", "qalc_interval")
STATUS = {"PASS": "GO", "FAIL": "NO-GO", "UNKNOWN": "INCONCLUSIVE"}


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    center = (p + Z * Z / (2*n)) / den
    radius = Z * math.sqrt(p * (1-p) / n + Z*Z / (4*n*n)) / den
    return max(0.0, center-radius), min(1.0, center+radius)


def gate(value, interval, threshold, direction):
    lo, hi = interval
    assert lo <= value <= hi
    return evaluate_check({"id": "synthetic", "threshold": threshold,
                           "interval": {"lower": lo, "upper": hi},
                           "direction": direction, "admissible": True,
                           "rationale": "Controlled synthetic evidence"})["status"]


def point(value, threshold, direction):
    return gate(value, (value, value), threshold, direction)


def verdict(*checks):
    return STATUS[aggregate(list(checks))]


def stable_rng(*parts):
    key = "|".join(str(p) for p in parts).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def pilot(scenario_id, n, seed, p_true, time_true):
    qr = stable_rng(scenario_id, n, seed, "quality")
    tr = stable_rng(scenario_id, n, seed, "time")
    q = sum(qr.random() < p_true for _ in range(n))
    t = sum(tr.random() < time_true-.5 for _ in range(n))
    return q/n, wilson(q, n), .5+t/n, tuple(.5+x for x in wilson(t, n))


def records():
    for sid, ((p_ideal, p_true), time, resources) in enumerate(
        itertools.product(PAIRS, TIMES, RESOURCES)
    ):
        oracle = "GO" if p_true >= .8 and time <= 1 and resources <= 1 else "NO-GO"
        rh = point(resources, 1, "maximum")
        for n, seed in itertools.product(SIZES, SEEDS):
            p, pi, t, ti = pilot(sid, n, seed, p_true, time)
            qp = point(p, .8, "minimum")
            tp = point(t, 1, "maximum")
            predictions = {
                "ideal_only": verdict(point(p_ideal, .8, "minimum")),
                "physical_quality": verdict(qp),
                "quality_time": verdict(qp, tp),
                "complete_point": verdict(qp, tp, rh),
                "qalc_interval": verdict(gate(p, pi, .8, "minimum"), gate(t, ti, 1, "maximum"), rh),
            }
            yield {"scenario": sid, "n": n, "seed": seed, "oracle": oracle,
                   "hardware_infeasible": resources > 1, "predictions": predictions}


def summarize(rows, policy):
    counts = {k: 0 for k in ("correct_go", "correct_no_go", "false_go", "false_no_go",
                              "inconclusive_oracle_go", "inconclusive_oracle_no_go")}
    for row in rows:
        truth = row["oracle"]
        pred = row["predictions"][policy]
        if pred == "INCONCLUSIVE":
            key = "inconclusive_oracle_go" if truth == "GO" else "inconclusive_oracle_no_go"
        elif pred == "GO":
            key = "correct_go" if truth == "GO" else "false_go"
        else:
            key = "correct_no_go" if truth == "NO-GO" else "false_no_go"
        counts[key] += 1
    positives = counts["correct_go"] + counts["false_no_go"] + counts["inconclusive_oracle_go"]
    negatives = counts["correct_no_go"] + counts["false_go"] + counts["inconclusive_oracle_no_go"]
    resolved = len(rows) - counts["inconclusive_oracle_go"] - counts["inconclusive_oracle_no_go"]
    def frac(a, b):
        return round(a/b, 6) if b else None
    return {**counts, "total": len(rows), "oracle_go": positives, "oracle_no_go": negatives,
            "false_go_rate": frac(counts["false_go"], negatives),
            "correct_go_rate": frac(counts["correct_go"], positives),
            "false_no_go_rate": frac(counts["false_no_go"], positives),
            "coverage": frac(resolved, len(rows)),
            "wrong_among_resolved": frac(counts["false_go"] + counts["false_no_go"], resolved)}


def retrospective():
    original = json.loads((ROOT / "cases/optimization/asset-split/verdict.json").read_text())
    evidence = json.loads((ROOT / "examples/asset-split.evidence.json").read_text())
    proposed = evaluate(evidence)
    return {
        "origin": "repository-reported values, no new scientific execution",
        "original_verdicts": {h["horizon"]: h["verdict"] for h in original["horizons"]},
        "illustrative_deployment_verdicts": {k: v["verdict"] for k, v in proposed["horizons"].items()},
        "interpretation": "Different decision intent and incomplete matched-quality evidence; original verdicts unchanged.",
    }


def build_report():
    rows = list(records())
    hardware_rows = [r for r in rows if r["hardware_infeasible"]]
    no_go_subset = [r for r in rows if r["predictions"]["qalc_interval"] == "GO"
                    and r["predictions"]["complete_point"] != "GO"]
    assert not no_go_subset
    assert all(r["predictions"][p] == "NO-GO" for r in hardware_rows
               for p in ("complete_point", "qalc_interval"))
    return {
        "protocol": "decision-policy-v0.1-controlled-synthetic",
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
        "scope": "synthetic structural/robustness test; not empirical industrial validation",
        "unique_scenarios": len(PAIRS)*len(TIMES)*len(RESOURCES),
        "sample_sizes": list(SIZES), "seeds": list(SEEDS), "scenario_replicates": len(rows),
        "oracle": "known synthetic generator parameters",
        "overall": {p: summarize(rows, p) for p in POLICIES},
        "per_sample_size": {str(n): {p: summarize([r for r in rows if r["n"] == n], p)
                                      for p in POLICIES} for n in SIZES},
        "invariants": {"interval_go_subset_of_point_go": True,
                       "exact_hardware_infeasibility_rejected": True},
        "retrospective": retrospective(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(build_report(), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
