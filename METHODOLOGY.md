# Quantum Application Lifecycle (QALC)
## Methodology specification — v0.2.0-draft

**Author/project:** Alberto Maldonado Romo · Quantum Application Lifecycle  
**Status:** v0.2 draft for review. Not a published standard or a validated industrial product.

### 1. Purpose and scope

QALC is a vendor-neutral, evidence-driven methodology to assess **whether, when and under what assumptions a quantum application is worth pursuing**. It links application semantics, competitive classical methods, quantum algorithms, compilation, error management, resource estimation and an auditable decision. The unit of evaluation is a defined application instance, candidate implementation and hardware scenario, not a vendor, algorithm family or entire industry.

The primary output is a decision dossier across NISQ, early fault-tolerant (EFTQC) and fault-tolerant (FTQC) scenarios. These are scenario labels, not calendar predictions. A well-supported negative result saves engineering effort and is a successful methodological outcome.

QALC is not a new solver, a claim of quantum advantage, a cloud platform or a hardware certification scheme. Reuse existing tools. Integrate evidence, not necessarily repositories.

### 2. Core principles

1. **Problem before circuit:** freeze the task, constraints, output and decision objective.
2. **Classical first:** establish exact small-instance references and strong practical baselines before claiming utility.
3. **Comparable outcomes:** use identical instances, accuracy/confidence and end-to-end accounting; distinguish expected objective values from feasible sampled solutions.
4. **Hardware-aware:** propagate compilation, noise, decoding and fault-tolerant costs; vary hardware assumptions rather than assign universal thresholds.
5. **Reproducible by default:** local CPU notebook (target <10 minutes for the teaching path); extended experiments and optional QPU runs separate.
6. **Traceable uncertainty:** label every result as analytical, simulated, hardware-measured, estimated or extrapolated; record intervals, validity range and assumptions.
7. **Fail honestly:** missing evidence is INCONCLUSIVE, not NO-GO; a failed required check yields NO-GO only within the registered scenario.
8. **Iterate or stop:** report limiting factors and the next informative experiment; do not force all eight layers to execute if a prerequisite fails.

### 3. Architecture

```mermaid
flowchart TD
  P["Application contract"] --> L1["1. Formulation"]
  L1 --> L2["2. Classical baseline"]
  L2 --> L3["3. Ideal quantum algorithm"]
  L3 --> L4["4. Hardware-aware compilation"]
  L4 --> L5["5. NISQ execution / QEM"]
  L4 --> L6["6. QEC / decoding evaluation"]
  L6 --> L7["7. Fault-tolerant resource estimation"]
  L5 --> E["Post-QPU: output recovery and scoring"]
  L6 --> E
  L7 --> E
  E --> L8["8. Decision per scenario"]
  L8 --> D["GO / NO-GO / INCONCLUSIVE + improvement targets"]
  D -. revise assumptions or candidate .-> P
```

The four original phases remain: Pre-QPU (1–4), QPU (5–6), Post-QPU (decoding, output recovery and evaluation across 6/8), Estimation and decision (7–8). Layers 5 and 6 are alternative or complementary paths, not a requirement to apply physical-near-term mitigation and full QEC sequentially. For FTQC, report an appropriately compiled *logical* workload as well as the NISQ-routed circuit if relevant. The same problem contract is shared by all paths.

### 4. Application contract (before running)

Register a stable case ID, protocol version, commit, owner, date and hypothesis. Freeze:

- Domain, business/scientific question, instance set and data source/license; synthetic vs real.
- Objective direction, constraints, required output (bitstring, distribution, observable, state, etc.), success predicate and tolerance.
- Candidate algorithms, parameter training procedure, allowed preprocessing, classical postprocessing and information available to each method.
- Baseline methods, implementation versions, tuning budgets and hardware.
- Scenarios: qubits, connectivity, native gates, noise/calibration, measurement/reset times, cycle/reaction times, code and decoder, error budget, allocation limits, uncertainty.
- Target quality and confidence; maximum wall time, physical qubits, cost or other required limits, and decision thresholds. Specify practical significance and whether speed, price, reliability or another benefit is the goal.
- Replication plan: seeds/instances, confidence method, stop rules, excluded runs and how oracle-derived parameters or training/test overlap are handled.
- Evidence required for intended decision. A simulated feasibility study is not a deployment approval.

For fair optimization comparisons, separate time to train from time to solve; amortization is allowed only with a documented workload and number of calls. For ML, lock splits and avoid leakage. For chemistry, specify basis, accuracy and reference method. A quantum algorithm's role can be sampling, optimization, estimation or simulation; do not impose MaxCut metrics on unrelated tasks.

### 5. Eight layer contracts

Each layer preserves the existing headline metric and additionally records an evidence bundle. A tool is interchangeable if it satisfies the layer contract.

| Layer | Inputs | Required evidence and outputs | Acceptance / next step |
|---|---|---|---|
| 1 — Formulation | Application contract | Mathematical model, encoding, objective mapping, qubits/ancillas/terms, feasibility predicate | Small-instance equivalence or stated approximation/error bound; verify constraints and classical-to-quantum mapping |
| 2 — Classical baseline | Same instances and target | Exact optimum/reference when tractable; best practical solver(s), distribution of quality, wall time, memory, budget, tuning | Establish reference and identical success definition; if classical already meets needs, document it — a quantum alternative can still compete on cost |
| 3 — Ideal algorithm | Encoding and baseline | Candidate circuit/parameters, ideal quality and success probability, optimization evaluations, resource counts | Validate output semantics and small cases; record training cost and candidate limitations. Ideal performance is a reference, not a formal upper bound on every noisy observable |
| 4 — Compilation | Candidate and target profile | Native circuit and mapping, two-qubit count/depth, duration, ancillas, logical rotation/T counts where relevant | Verify semantic equivalence or bounded approximation, layout, topology and routing provenance |
| 5 — Execution and QEM | Compiled physical circuit, profile | Raw and mitigated estimates, finite-shot statistics, calibration/noise assumptions, QPU/CPU time and overhead | Report uncertainty and cost. Mitigated expectation does not automatically imply a usable sampled solution |
| 6 — QEC and decoding | Logical workload, code, hardware/noise | Physical/logical error rates, code distance, logical error per round and suppression factor, decoder accuracy/latency, code overhead | Verify error-budget compatibility and distinguish memory experiments from end-to-end logical computation |
| 7 — FT resource estimation | Logical counts or compiled program, QEC evidence, error budget | Logical/physical qubits, code distance, T/Toffoli counts, factory assumptions, cycle and reaction time, runtime bounds, uncertainty | Cross-check estimator assumptions, factory throughput, routing, classical control; label projections, approximation and extrapolation |
| 8 — Decision | All applicable evidence and decision contract | Matched task quality/confidence, end-to-end time/cost, feasibility, scenario verdict, limiting factor, improvement target | Apply versioned checks; do not generalize beyond evidence. Post-QPU processing and decoder delays must be included |

Cross-cutting system layer: CPU/GPU/QPU/FPGA orchestration, communication and memory, queue policy, batching, calibration, scheduling, provenance and classical postprocessing.

If a layer is skipped, record the reason and downstream consequences. A missing applicable required measurement cannot be silently marked as passing.

### 6. Metrics and comparison rules

Maintain one headline metric per layer for readability; store supporting values and units separately.

- **Quality:** feasibility rate, probability of meeting target, optimality gap, approximation ratio for valid nonnegative maximization objectives, domain-specific error, confidence bounds.
- **Cost:** end-to-end time, memory, shots, dollars where a pricing/allocation model is supplied; optionally energy. Do not compare GPU simulation wall time against QPU kernel time as an equivalent full workload.
- **Hardware:** physical and logical qubits, gate mix, two-qubit depth, native duration, cycle time, error per operation/round, logical error and decoder latency.
- **Scale:** multiple instance sizes and seeds, matched quality at each size. Label measured/interpolated/extrapolated points. Report uncertain crossover as unknown.
- **Adoption:** installation success, reproducibility from clean environments, external replicators, contributor counts, use in external studies. Distinct from scientific utility metrics.

For IID independent samples with success probability s, the shots needed for confidence c are
`ceil(log(1-c)/log(1-s))` for 0<s<1 and 0<c<1. s=0 implies no finite shots, s=1 implies one. Use a conservative lower confidence bound on s for a conservative shot estimate; correlations need a different model.

For a declared number of repeated solves M, use a consistent accounting boundary, e.g.:

```
T_per_solve = (T_preprocess + T_train + T_compile) / M
            + T_queue + T_transfer + T_execute
            + T_decode + T_postprocess
```

Count all evaluations and mitigation shots in T_execute unless explicitly charged elsewhere; report cold-start separately. For batch/asynchronous overlap, measure critical-path wall time rather than add overlapped intervals. Report queue wait separately as well as end-to-end time, so results can be compared across policies. If preprocessing reduces the instance using problem-specific knowledge, charge it and disclose information access.

For estimated physical resource needs, use distinct scenario inputs rather than treat memory-code simulation as application fidelity. A conservative failure-budget bound can use sum of component failure probabilities (union bound); distinguish logical errors per round, per logical operation and total circuit failure. Propagate uncertainties in model and data separately; extrapolations with untested assumptions remain conditional.

### 7. Decision gates

For each scenario, preregister a set of applicable requirements grouped into three gates (compatible with existing LIFECYCLE.md):

- **Quality:** quantum method meets target output quality and required confidence; constraints satisfied. Classical and quantum values must describe the same task/statistic.
- **Cost / value:** compare matched-quality wall time or other declared objective against reference; account for training, shots, transfer, decoding and postprocessing. Optional business constraints must be explicitly registered.
- **Feasibility:** scenario capacity, connectivity and error/reliability budget are met; all resources required for the method fit, including decoder/factories if needed.

For a minimum threshold r with conservative interval [L,U], mark PASS if L >= r, FAIL if U < r, otherwise UNKNOWN. For a maximum threshold r, PASS if U <= r, FAIL if L > r, otherwise UNKNOWN. Strict superiority can be specified using a positive margin in the registered threshold. For quantum/classical comparisons, use an interval for the difference or ratio directly, including uncertainty in both methods. A point alone may be used only if exact for the registered check, or explicitly designated a deterministic modeled result under fixed assumptions.

Missing, incomparable, insufficient or inadmissible evidence is UNKNOWN. Store the reason; never substitute zero. The proposed decision evaluator applies these rules only to evidence accepted under the registered protocol; otherwise it returns UNKNOWN even if a numeric interval exists.

| Condition | Scenario verdict | Action |
|---|---|---|
| Every required check PASS | GO | Next registered objective; for projected hardware this means conditional feasibility, not real deployment |
| At least one required check FAIL | NO-GO | Record failed check(s), deficit, possible mitigation and retest conditions |
| No FAIL but one or more UNKNOWN | INCONCLUSIVE | Collect missing evidence; identify cheapest decisive experiment |

A NOT_APPLICABLE check must not be required in the contract; document omissions in the protocol and retain a meaningful applicable check in each gate. Every NO-GO concerns the registered candidate/scenario; a different circuit, algorithm, instance or hardware can change it. An infeasible candidate can be stopped early without pretending later layers were evaluated.

**Distinguish decision intent:** research GO funds a bounded experiment to close uncertainty; deployment GO requires evidence against operational constraints. The sidecar evaluates one registered decision intent, not automatically both. Label all projected decisions as conditional.

### 8. Reproducibility and evidence interface

Existing repository conventions remain:

- `cases/<domain>/<case>/pipeline.ipynb` + source/build/run helpers.
- `verdict.json` and `schema/verdict.schema.json`: this draft does not change them. Since release 0.2.0 the schema also accepts `PARTIAL-GO` and the optional fields `checks`, `variants` and `best_variant`; earlier verdicts stay valid.
- `tools/build_cases_table.py` remains the existing summary generator.

Proposed optional sidecar: `decision_evidence.json`, validated against `schema/decision-evidence.schema.json`. It carries a protocol ID, frozen case SHA, decision intent, evidence checks (threshold and unit, interval, kind, admissibility, source and rationale) and three horizon scenarios. `tools/evaluate_decision.py` computes auditable statuses and margins. Store raw outputs, calibrated profile, seeds, package locks, artifact hashes, test logs and references beside each case. Maintain separate records for reported, independently reproduced and hardware-validated outcomes. An independent person should be able to reproduce the evidence from a clean environment; distinguish that from running the author's notebook.

The sidecar is a draft decision contract, not an experiment generator, automatic assessor of evidence admissibility or replacement for the existing verdict records. Do not automatically copy its retrospective example into published case results.

### 9. Repository ecosystem: proposed responsibilities

| Repository | Role in QALC |
|---|---|
| [quantum-application-lifecycle](https://github.com/MaldoAlberto/quantum-application-lifecycle) | Canonical method, schema, examples and cross-domain benchmarks |
| [qregime](https://github.com/MaldoAlberto/qregime) | Candidate circuit/hardware/reliability assessment feeding compilation, QEC, estimation and decision |
| [labs-hubo-qaoa](https://github.com/MaldoAlberto/labs-hubo-qaoa) | Formulation, exact/sampling baselines, compilation and IBM hardware evidence; distinguish oracle-angle sampling from solving |
| [qaoa-feasibility-boxes](https://github.com/MaldoAlberto/qaoa-feasibility-boxes) | Constraint feasibility and parameter transfer; symmetric penalty-only results not general objective/hardware results |
| [Draper_ZNE](https://github.com/MaldoAlberto/Draper_ZNE) | QEM case: Fourier adder and ZNE |
| [steane-code](https://github.com/MaldoAlberto/steane-code) | QEC education and decoder checks; simple noise models |
| [shor-resource-estimate](https://github.com/MaldoAlberto/shor-resource-estimate) | Resource-estimation methodology and model cross-checks |
| [cpu-to-qpu](https://github.com/MaldoAlberto/cpu-to-qpu) | Heterogeneous architecture and timing accounting |
| [dqc-qem-qec-tutorial](https://github.com/MaldoAlberto/dqc-qem-qec-tutorial) | Candidate teaching bridge for dynamic circuits and error management (integration not verified here) |

Keep independent repositories. Link exact commits and output contracts, not simply README URLs. Treat upstream forks as dependencies, not original contributions. No integration is claimed solely by this mapping.

### 10. Asset-split pilot: what exists and what remains

Existing case documents weighted MaxCut on eight synthetic assets, depth-2 QAOA, approximation ratios 1.000 (classical local search), 0.8872 (ideal) and 0.8288 (mitigated expectation); 161 routed CZ; estimated 27,250 physical qubits and ~41 ms FT solve under stated assumptions. The recorded verdict is NO-GO in all three horizons. It reports no QPU execution for this case. Its original decision is preserved.

Under this stricter draft, mitigated exact expectation must not be treated as an estimate of the success distribution. The classical timing and FT estimate do not establish matched-quality TTS; fixed 65 shots and omitted training are optimistic. QEC memory suppression is not full-circuit reliability. At larger N quality comparison is missing. The retrospective example therefore records diagnostic values without admitting them as deployment decision evidence; the evaluator returns INCONCLUSIVE for that new intent. This does not reverse the earlier scoped NO-GO or claim future utility.

Next experiment: register a matched-quality target and multiple instances, improve classical baseline, estimate finite-shot success with intervals, include classical training and postprocessing, reconcile noise and hardware models, and run sensitivity over cost/error parameters. Prioritize the inexpensive classical and simulation checks before optional real hardware.

### 11. Implementation roadmap

| Stage | Deliverable | Exit condition |
|---|---|---|
| A — Specify | Methodology, schema, evaluator, unit tests, example | Valid schema, deterministic gate logic, old verdicts unaffected |
| B — Revalidate asset split | Frozen protocol, matched outcome metrics, noise sensitivity, clean installation | Every applicable check supported or explicitly unknown |
| C — Integrate qregime | Adapter from versioned circuit and scenario to evidence | Regression cases reproduce accepted results, compare estimators |
| D — Generalize | One additional optimization case (LABS), one non-optimization case | Same core contract works across problem types; distinguish simulation and hardware |
| E — External validation | Tagged release, reproducibility report, independent reviewers/replicators | Document mismatches and limitations; publish results and feedback |
| F — Industrial pilot | One stakeholder with target, budget, workload and acceptance criteria | Decision dossier and documented stakeholder review |

Suggested ownership: maintain method centrally, domain experts review classical baselines and use cases, compiler/QEC specialists review assumptions, application owner accepts decision requirements, independent reviewer validates evidence. One person can initially fulfill several roles; record conflicts and avoid labeling internal reviews independent.

### Decision-policy pilot

The [controlled synthetic benchmark](benchmarks/decision-policy/README.md) compares restricted policies, a complete point-estimate policy and the interval-based QALC decision engine. Its oracle is a known synthetic generator, not an independent industrial assessment. Use it to inspect false acceptance, false rejection and abstention trade-offs; do not infer real-world savings or scientific superiority from it. The protocol specifies the next held-out application validation.

### 12. Positioning and claims

Use **Quantum Application Lifecycle: an open methodology for evidence-based quantum application assessment**. Differentiator to investigate: linking classical baselines, physical execution, error management, resource estimation and scenario decisions in one traceable contract. Originality, generality and practical value require a systematic related-work review and external validation; no claim of first, standard status or demonstrated quantum advantage is made.

Primary project sources: [README](https://github.com/MaldoAlberto/quantum-application-lifecycle/blob/main/README.md), [LIFECYCLE](https://github.com/MaldoAlberto/quantum-application-lifecycle/blob/main/LIFECYCLE.md), [existing schema](https://github.com/MaldoAlberto/quantum-application-lifecycle/blob/main/schema/verdict.schema.json), [asset-split case](https://github.com/MaldoAlberto/quantum-application-lifecycle/tree/main/cases/optimization/asset-split). Existing results are reported by the repository; the draft does not independently rerun quantum experiments.
