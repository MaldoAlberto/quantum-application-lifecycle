# QALC decision-policy pilot: advantages and trade-offs

This benchmark tests the proposed decision engine against restricted evaluations and a complete point-estimate policy. It is a **controlled synthetic experiment**, not a claim of quantum advantage, real-world prediction accuracy or realized savings.

## Reproduce

From repository root, with the lightweight methodology requirements installed:

```sh
python benchmarks/decision-policy/run_benchmark.py --output /tmp/qalc-benchmark.json
diff -u benchmarks/decision-policy/results.json /tmp/qalc-benchmark.json
python -m unittest discover -s tests -v
```

[Protocol](PROTOCOL.md) · [Executable](run_benchmark.py) · [Full results](results.json)

## Results

128 controlled scenarios, 5 seeds and 3 pilot sample sizes (32, 128, 512); 1,920 paired scenario-replicates. The generator contains 240 GO and 1,680 NO-GO observations across replicates. Oracle labels come from known synthetic generator parameters, unavailable to physical-data decision policies. All policies operate on the same scenarios; restricted methods deliberately omit some gates.

| Policy | False GO / 1,680 oracle NO-GO | Correct GO / 240 oracle GO | False NO-GO | Coverage |
|---|---:|---:|---:|---:|
| Ideal quality only | 1,200 (71.43%) | 240 (100%) | 0 | 100% |
| Sampled physical quality only | 757 (45.06%) | 202 (84.17%) | 38 | 100% |
| Quality + time | 312 (18.57%) | 182 (75.83%) | 58 | 100% |
| Complete point-estimate policy | 62 (3.69%) | 182 (75.83%) | 58 | 100% |
| Complete interval policy (QALC) | 0 (0%) | 60 (25%) | 0 | 74.17% |

"False GO" means an acceptance of a candidate that violates at least one registered synthetic requirement. "Correct GO" is appropriate acceptance of a truly feasible case. Coverage is the fraction resolved as GO or NO-GO.

The most informative comparator is **complete point-estimate policy**: same information, gates and thresholds; only uncertainty treatment differs. The interval policy resolved 1,424/1,920 cases, all correctly in this finite synthetic experiment. It deferred 496 cases (26%): 180/240 truly viable cases and 316/1,680 truly nonviable cases. Zero observed false GO is not a guarantee of zero risk.

### Sample-size sensitivity

| Pilot samples per metric | Point false GO | Interval false GO | Interval correct GO / 80 oracle GO | Interval coverage |
|---:|---:|---:|---:|---:|
| 32 | 35 | 0 | 11/80 | 67.34% |
| 128 | 21 | 0 | 21/80 | 75.78% |
| 512 | 6 | 0 | 28/80 | 79.38% |

Increasing the evidence budget resolved more cases in this constructed experiment. It also costs more measurements, which must be charged in real comparisons. A practical decision framework needs to optimize the cost of information collection as well as risk; no universally optimal confidence level is established.

## What the pilot establishes — and what it does not

- Mechanistic check: complete policies reject exact hardware-budget violations; conservative acceptance is a subset of point acceptance.
- Uncertainty test: the interval policy reduces false GO and false NO-GO in these scenarios, but at the cost of more abstention and fewer correctly accepted opportunities.
- Auditability: protocol, raw generator specification, code, seed policy and machine-readable report are included.
- Retrospective asset split: original NO-GO in all horizons is preserved. The distinct new deployment-intent check is INCONCLUSIVE because matched quality, time and feasibility evidence are incomplete.
- **Not established:** superiority over independent industry methods; reduction in actual costs, empirical predictive validity across applications, vendor interoperability, or quantum advantage. Scenarios intentionally follow the same gates as oracle. They are not independent industrial observations.

Next validation: hold-out workload profiles, independently executed outcomes and strong matched-quality classical baselines; collect full cost and resource measurements, quantify calibration and report the decision-risk/abstention trade-off. See [protocol](PROTOCOL.md#real-validation--next-stage-not-completed).
