# Quantum Application Lifecycle

**Open-source tools to decide which quantum application is worth it, today and in the near future.**

> The QPU is not a luxury: it is a tool, and you must understand when to use it.
> *La QPU no es un lujo: es una herramienta, y hay que entender en qué momento usarla.*

Most quantum demos stop at an algorithm that returns a number. Real projects break between the
algorithm and the decision. This repository is a method for closing that gap: take one application
through every step a real project needs, using free, local tools from several communities, and end
with a verdict for three hardware horizons:

- **Today**: noisy devices (NISQ), with error mitigation.
- **Near future**: early fault-tolerant machines (EFTQC).
- **Later**: full fault tolerance (FTQC).

Each step has one tool, one job and one number, and each number either passes or fails a check.
The repository is organized **by application**: the method lives at the top level, and each
application is a case study under `cases/`. New cases are added over time
(see [CONTRIBUTING.md](CONTRIBUTING.md)).

For the proposed formal contracts, evidence requirements and decision evaluator, see
[Methodology v0.2 (draft)](METHODOLOGY.md). Existing case verdicts are unchanged.
See the [controlled synthetic decision-policy benchmark](benchmarks/decision-policy/README.md)
for the risk/abstention trade-off (not a real-world validation).

**Want to take part?** Bring a problem, repeat a result or help write the [open paper](OPEN_PAPER.md).

## The lifecycle: 4 phases, 8 layers

| Phase | Layers | Question it answers |
|-------|--------|---------------------|
| **Pre-QPU** | 1 Formulation, 2 Classical baseline, 3 Algorithm (ideal simulation), 4 Compilation | Is the problem well posed, how good is the classical answer, what does the ideal quantum algorithm reach, and what does the circuit cost on a real connectivity? |
| **QPU** | 5 Execution + error mitigation, 6 Error correction | What survives the noise, what does mitigation recover and at what shot cost, and does a code suppress errors at this error rate? |
| **Post-QPU** | decoding, post-processing and evaluation (part of 6 and 8) | Decode syndromes, turn shots into an answer, and score it against the baseline. |
| **Estimations & decision** | 7 Fault-tolerant resource estimation, 8 Decision per horizon | What would a fault-tolerant machine need, and is it worth it today, in the near future, or later? |

The longer description of each phase and the decision rule is in [LIFECYCLE.md](LIFECYCLE.md).
Terms are defined in [GLOSSARY.md](GLOSSARY.md).

### Layers, tools and outputs (as used in the first case)

| # | Layer | Phase | Open-source tool (cross-check) | Runs on (hybrid deployment) | Output |
|---|-------|-------|--------------------------------|-----------------------------|--------|
| 1 | Formulation | Pre-QPU | networkx + PennyLane `qml.dot` | CPU | Hamiltonian, qubit and term count |
| 2 | Classical baseline | Pre-QPU | NumPy brute force + local search | CPU | optimum C\*, heuristic ratio and time |
| 3 | Algorithm (ideal sim) | Pre-QPU | PennyLane + Catalyst `qml.qjit` + JAX/optax | CPU+QPU loop | approximation ratio, P(opt) |
| 4 | Compilation | Pre-QPU | pytket (PennyLane `transpile`) | CPU (GPU optional) | routed 2-qubit gate count and depth |
| 5 | Execution + mitigation | QPU | Mitiq ZNE on PennyLane `default.mixed` (`qml.mitigate_with_zne`) | QPU shots + CPU | noisy and mitigated ratio, shot overhead |
| 6 | Error correction + decoding | QPU / Post-QPU | Stim + PyMatching (PennyLane repetition-code demo) | QPU + decoder | logical error per round, Λ |
| 7 | Fault-tolerant estimate | Estimations | Microsoft Resource Estimator, `qdk` `LogicalCounts` (surface-code formula) | CPU | code distance, physical qubits, T factories, time per shot |
| 8 | Decision per horizon | Decision | one table, go / no-go rule, scale curve | CPU | verdict today / near future / later, and the number that would have to change |

In the case studies everything runs on a laptop CPU in simulation. The "Runs on" column says where
each layer would run in a real hybrid deployment.

## Cases

<!-- CASES:START -->
| Domain | Case | Qubits | Today (NISQ) | Near future (early FT) | Later (full FT) | Last tested |
|--------|------|--------|--------------|------------------------|-----------------|-------------|
| machine-learning | [fraud-detection](cases/machine-learning/fraud-detection/) | 6 | NO-GO | NO-GO | NO-GO | 2026-12-23 |
| materials | [spin-dynamics](cases/materials/spin-dynamics/) | 20 | NO-GO | NO-GO | NO-GO | 2026-12-23 |
| optimization | [asset-split](cases/optimization/asset-split/) | 8 | NO-GO | NO-GO | NO-GO | 2026-12-18 |
<!-- CASES:END -->

**What each sector still needs to reach a GO, and how to propose a problem: [SECTORS.md](SECTORS.md).**

How far each case is from a GO, with its margin against the strongest classical control: [SCORECARD.md](SCORECARD.md).

This table is generated from each case's `verdict.json` by `python tools/build_cases_table.py`;
do not edit it by hand. The numbers behind each verdict are in the case README. For the first case:
mitigated QAOA ratio 0.829 vs 1.000 for classical local search (today); surface-code Λ ≈ 1.3 at the
assumed 8e-3 two-qubit error (near future); 27,250 physical qubits and about 41 ms per solve vs
under 0.1 ms for local search (later).

A NO-GO is a useful answer, not a failure: each verdict names the number that would have to change
for a GO. Verdicts apply to the instance studied, not to the application domain in general.

## Install

Python 3.11. Pinned versions are in [requirements.txt](requirements.txt). Mitiq and cirq-core must
be installed with `--no-deps` so they do not downgrade NumPy:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps mitiq==1.1.0 cirq-core==1.6.1
.venv/bin/pip install duet sortedcontainers tabulate sympy pandas scipy tqdm
```

`pip check` warns that mitiq wants numpy < 2.3 and cirq-core wants pandas ~= 2.1. Neither caused a
runtime problem in our tests. Each case notebook also has an installation cell that installs only
missing packages, so it runs in Google Colab.

Run a case (example: the first case):

```
cd cases/optimization/asset-split
python build_pipeline.py   # only if you changed the notebook source
python run_pipeline.py     # executes pipeline.ipynb in place, a few minutes on a laptop
```

Last tested 2026-12-17 with python 3.11, numpy 2.4.6, pennylane 0.45.1, pennylane-catalyst 0.15.0,
jax 0.7.1, optax 0.2.9, pytket 2.18.6, mitiq 1.1.0, cirq-core 1.6.1, stim 1.16.0, pymatching 2.4.0,
qsharp 1.31.0, qdk 1.35.0.

## Repository layout

```
README.md            the method (this page)
LIFECYCLE.md         each phase and layer in detail, and the decision rule
GLOSSARY.md          plain-words definitions
CONTRIBUTING.md      how to add a case
templates/case-template/   checklist and skeleton for a new case
cases/<domain>/<case>/     one directory per application case study (emits verdict.json)
schema/verdict.schema.json  fixed results format every case writes
tools/build_cases_table.py  rebuilds the Cases table above from cases/**/verdict.json
tools/scorecard.py          writes SCORECARD.md and SECTORS.md; --against HEAD checks that a re-run reproduces the numbers
```

## How to add a case

Copy `templates/case-template/` to `cases/<domain>/<case>/`, fill the 8 layers, and report the
required outputs: one number per layer, a verdict table per horizon, the list of assumptions,
and a `verdict.json` written by the notebook that matches
[schema/verdict.schema.json](schema/verdict.schema.json).
Keep it vendor-neutral, pin versions, and make sure the notebook runs on a laptop CPU in under
10 minutes. Details in [CONTRIBUTING.md](CONTRIBUTING.md).

## Related work

We did not find an open tutorial that takes one application through compilation, error
mitigation, error-correction simulation and fault-tolerant resource estimation with free tools
from several communities, and ends in an explicit go/no-go decision. The closest work, by what it
covers, and how this repository differs:

- Pairwise tool tutorials: Mitiq + Stim (ZNE on logical randomized benchmarking, Unitary Fund,
  2023); pytket inside other SDKs (Quantinuum docs); Mitiq on cloud devices. Here the same kind of
  tools are chained on one application, each feeding the next layer.
- Multi-SDK infrastructure: qBraid transpiler (arXiv:2406.06836); QED-C application-oriented
  benchmarks (arXiv:2402.08985; performance, not decisions); Quantum Executor (arXiv:2507.07597).
  Here: a method for deciding, not a platform for running.
- Resource estimation in the application workflow: "Utilizing Resource Estimation for the
  Development of Quantum Computing Applications" (IEEE QCE 2024, arXiv:2402.12434); AutoQuREO
  (arXiv:2608.12936). Here: classical baseline, NISQ mitigation and a QEC simulation come before
  the estimate, and a scale curve after it.
- Fault-tolerant cost of QAOA: arXiv:2609.39922 (shallow QAOA, cultivation vs distillation at
  p = 1e-3; with cultivation, magic-state error exceeds the budget beyond n of about 42);
  arXiv:2511.20947 (early-FT compilation pipeline; 5-qubit QAOA break-even at 2,517 physical
  qubits, d = 11); arXiv:2504.01897 (QAOA + amplitude amplification threshold). Here: a small,
  reproducible estimate tied to a trained circuit.
- End-to-end FT estimate for portfolio optimization: arXiv:2211.12489 (quantum interior point
  methods, not QAOA).
- Evaluation of use cases across problems, the closest group:
  - QCHALLenge (arXiv:2601.08578) rates industrial optimization and machine-learning use cases with five common criteria,
    classical comparisons, a three-color verdict and open code.
  - ITBQ, "What is a good use case for quantum computers?" (arXiv:2506.15426), rates use cases on four criteria, with
    examples from chemistry and spectroscopy.
  - "The Grand Challenge of Quantum Applications" (arXiv:2511.09124) describes five stages from an idea to a deployed
    application, and asks the field to value well-documented negative results.
  - Application readiness levels for quantum utility (arXiv:2303.02138), and a three-lens view of commercial readiness
    (arXiv:2612.16533).
- Decision rules and requirements for one application: a benchmark for breast-cancer screening with rules fixed before the
  runs (arXiv:2612.08813), and the hardware that an industrial shift-scheduling problem would need (arXiv:2408.02587).
- Vendor-managed workflow platforms (Haiqu Orqid, Q-CTRL Fire Opal FTQC, Classiq) cover parts of
  this chain as paid or single-vendor products. This repository uses only free, local tools.

**What we do not claim.** Evaluating use cases with common criteria is not new, and neither is fixing a decision rule before
the runs. **What we try to add** is the combination, in the open and across sectors: for each case, the main blocker, what was
tested and is not enough, and the measured change that would bring it closer to a GO (see [SECTORS.md](SECTORS.md)). If you
know of work that already does this, please
[tell us](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=challenge-a-result.yml).

The comparison of the first case's layer-7 numbers with published QAOA estimates is in the
[case README](cases/optimization/asset-split/README.md#layer-7-vs-published-qaoa-estimates).

## License

MIT. See [LICENSE](LICENSE).

## Citation

If you use this repository, please cite it. See [CITATION.cff](CITATION.cff).
