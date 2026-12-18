# Decision-policy benchmark — controlled synthetic pilot (v0.1)

## Question

Does evaluating quality, matched-quality cost and hardware feasibility together reduce inappropriate GO decisions relative to policies that inspect only a subset? Does accounting for measurement uncertainty reduce risky acceptances relative to a complete point-estimate policy, and at what cost in abstentions?

This pilot checks decision-engine behavior, not the empirical performance of quantum algorithms or industrial cost savings. Its scenarios are intentionally synthetic. They cannot establish that QALC outperforms an independent real-world framework, because the oracle uses the same three registered requirements. This is a structural/robustness test and a preparation for held-out application validation.

## Frozen design

- Thresholds: probability of producing a feasible output meeting a fixed quality target >= 0.80; matched-quality time ratio (quantum/classical) <= 1.00; required hardware/budget <= 1.00.
- Eight (ideal, physical) success-probability pairs: (0.75,0.65), (0.79,0.78), (0.85,0.65), (0.85,0.78), (0.85,0.82), (0.95,0.82), (0.95,0.93), (0.99,0.98).
- Four true mean time ratios: 0.65, 0.97, 1.03, 1.35. Each modeled observation is 0.5 or 1.5, with probability of the latter equal to mean minus 0.5. This is a bounded toy latency model, not measured runtime.
- Four exact hardware-budget ratios: 0.70, 0.98, 1.02, 1.30.
- Cartesian product: 128 distinct scenarios. Pilot sample sizes: 32, 128, 512. Replicate seeds: 7, 19, 41, 73, 101. Each scenario's pilot uses separate deterministic random substreams for quality and time; policies share the observations. No fit or threshold tuning on the results.
- Oracle: known generator probability, known generator mean latency, exact hardware limit. A true GO requires all three inequalities, otherwise true NO-GO. No oracle probability or true mean latency is supplied to the physical-data policies.
- Uncertainty: Wilson intervals with z=2.241402727 (approximate marginal 97.5% coverage per sampled metric; Bonferroni target roughly 95% jointly for the two intervals, not a strict finite-sample guarantee). Time interval is the linear transform of a Bernoulli interval. Resource ratio is exact in this synthetic setup, so its interval is degenerate.

## Comparators and primary outcomes

1. Ideal quality only: accepts if ideal probability meets the target. Represents a restricted noiseless feasibility check, not a recommendation for deployment.
2. Physical quality only: point estimate of sampled success probability.
3. Quality + time: point estimates for both sampled metrics, no capacity gate.
4. Complete point policy: point estimates for quality and time plus exact hardware ratio.
5. Complete interval policy (QALC): pass/fail/unknown for each gate using the shared evaluator. FAIL dominates UNKNOWN; all PASS yields GO; otherwise INCONCLUSIVE.

Primary: false GO count/rate among oracle NO-GO cases (lower is better), correct GO rate among oracle GO cases (higher is better), decision coverage (GO or NO-GO), wrong decisions among resolved cases. Also report false NO-GO, total correct, abstentions and per-size results. A false GO is a wrong deployment recommendation under this toy objective, not measured dollars saved. No significance tests or general population inference: scenarios and replicates are paired and intentionally constructed.

## Retrospective application check

Use the already-recorded eight-asset case and v0.2 evidence sidecar without changing official verdicts. Distinguish the mitigated expectation ratio from feasible sampled output and runtime from matched-quality end-to-end cost. The old scoped NO-GO remains unchanged; new deployment-intent check is INCONCLUSIVE. This tests honest handling of missing evidence, not actual prediction.

## Success criteria (pilot)

- Deterministically regenerate the report and check totals against 128 × 5 scenarios per sample size.
- Report both false-GO and lost-opportunity/abstention trade-offs.
- Complete interval policy must not admit a GO rejected by the complete point policy on the same pilot (because a conservative pass implies a point pass), and a scenario with exact resource infeasibility must always be rejected by either complete policy.
- No change to original verdict data, schema or notebook.
- Treat any benefit over incomplete policies as internal behavior only. Complete point comparison isolates the effect of uncertainty at identical scope.

## Real validation — next stage, not completed

Register before observing outcome. Select multiple instances in each of at least two different domains, with held-out problem sizes and hardware profiles. Include strong classical solvers and their tuning/calibration costs. Define matching output quality, confidence and resource budgets upfront. Compare evaluator predictions to independently executed workload, estimated versus measured costs, and blinded expert assessments, not labels computed from the same gates. Report error, calibration, false-GO/false-NO-GO, coverage, uncertainty and actual time/QPU expenditure. Track additional work required by the full process. Consider a complete external baseline with equal information and a decision protocol authored independently. No quantum speedup is required.

The protocol is recorded with the code and report. It is not an independent or publicly preregistered study.
