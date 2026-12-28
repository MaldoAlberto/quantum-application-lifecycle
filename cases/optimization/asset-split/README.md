# Optimization / Asset split: one application, eight layers

> Split 8 assets into two baskets so that correlated assets land in different baskets, and decide
> whether a QPU is worth it today, in the near future, or later.

**Status:** last tested 2026-12-18. `pipeline.ipynb`: 74 cells, 0 errors, about 2 min (131 s) on a Linux CPU (Python 3.13); validated end to end in Google Colab (Python 3.13): 0 errors, about 5 min (313 s); the stored outputs are from that Colab run, except Section 8.7, added on 2026-12-23 and run separately on a laptop.

## Two questions, two answers

| Question | Compared with | Answer today |
|---|---|---|
| **1. Does the quantum component work?** | a random split, its own ideal version | **Yes, in simulation.** At 8 assets the ratio is 0.887 ideal, 0.769 with noise and 0.829 after mitigation; a random split gives 0.683. Not tested on hardware |
| **2. Is it worth using a QPU?** | the best classical alternative | **No (NO-GO).** Local search already reaches 1.000 at 8 assets, and QAOA as a helper of local search does no better than random starts |

Question 1 describes results that were already known; it is not a pre-set test. `verdict.json` answers question 2.

![The 8-layer pipeline for this case](figures/pipeline.png)

Spanish version of the figure: [figures/pipeline_es.png](figures/pipeline_es.png).

## Problem

The asset split is weighted MaxCut on the correlation graph, with w_ij = rho_ij for rho_ij > 0.15.
A larger cut means more correlation mass split across baskets, so less correlation inside each
basket. The data is a seeded synthetic sector-factor model (3 sectors, 8 assets, 500 days), not
real market data. QAOA with p = 2 is the quantum algorithm.

## Layers (one tool, one job, one number)

Each layer uses a free, local tool, and the tools come from different vendors and communities.
A PennyLane-only path stays in each layer as a cross-check.

| # | Layer | Runs on | Tool (cross-check) | Number (this run) |
|---|-------|---------|--------------------|-------------------|
| 1 | Formulation | CPU | networkx + PennyLane `qml.dot` | 8 qubits, 14 ZZ terms; Hamiltonian max = C* |
| 2 | Classical baseline | CPU | NumPy brute force + local search | C* = 3.186 in 0.02 ms; 20-start LS ratio 1.000 |
| 3 | Algorithm | CPU+QPU loop | PennyLane + Catalyst `qjit` + JAX/optax | QAOA ratio 0.852 (p=1), 0.887 (p=2); P(opt) 0.069 |
| 4 | Compilation | CPU (GPU optional) | pytket `FullPeepholeOptimise` + `DefaultMappingPass` (PennyLane `transpile`) | 2q gates 56 -> 161 on a line at p=2 (PennyLane: 212) |
| 5 | Noise + mitigation | QPU shots + CPU | Mitiq ZNE, executor = PennyLane `default.mixed` (`qml.mitigate_with_zne`) | ratio 0.769 noisy -> 0.829 ZNE+readout (ideal 0.887); Mitiq = qml to 7e-15 |
| 6 | Error correction | QPU + decoder | Stim + PyMatching memory experiments (PennyLane rep-code demo) | surface code Lambda = 1.33 at p = 8e-3, 10.2 at p = 1e-3 |
| 7 | FT estimate | CPU | Microsoft Resource Estimator, `qdk.estimator.LogicalCounts` (our surface-code formula) | `qubit_gate_ns_e4`, 0.1% budget: d = 5, 27,250 physical qubits (26 T factories), 0.64 ms/shot |
| 8 | Decision | CPU | one table, go / no-go rule | NO-GO at 8 assets: all three checks fail |

PennyLane-only path vs the multi-tool path, same instance:

| Layer | PennyLane-only | Multi-tool |
|-------|----------------|------------|
| 4 | line-routed p=2: 212 CZ, 2q depth 123 | pytket: 161 CZ (-24%), 2q depth 98; degree-3 fragment 176 -> 134 |
| 5 | 212-CZ circuit: 0.751 -> 0.805 | Mitiq on the 161-CZ pytket circuit: 0.769 -> 0.829; qml ZNE on the same circuit gives the same value |
| 6 | 3-qubit rep code: 8 -> 40 qubits, fixes X, blind to Z (kept) | surface Lambda 1.33 (p = 8e-3), 10.2 (p = 1e-3, textbook assumes 10) |
| 7 | T = 2,510, d = 15, 11,225 physical qubits, no factories | d = 11 at p = 1e-3 (e3, 0.1%): 6,050 algorithm + 251,680 factory qubits; e4: 27,250 in total |

## Verdict per horizon

| Horizon | What decides it | Tool(s) | Verdict (8 assets) | What would have to change for GO |
|---------|-----------------|---------|--------------------|----------------------------------|
| **Today (NISQ)** | Noisy, routed, mitigated QAOA ratio vs the classical heuristic, and the QPU shot bill | PennyLane + Catalyst, pytket, Mitiq | **NO-GO.** Mitigated 0.829 vs 1.000; about 63 million QPU shots for a 256-split space | The mitigated ratio must beat the heuristic at a size the heuristic gets wrong. The routed circuit must stay under about 200 CZ (one expected error) and ZNE under 10^6x shots; both limits are crossed from N = 12 |
| **Near future (early FT)** | Does the code suppress errors at the device's error rate, and what does an EFTQC machine cost? | Stim + PyMatching, Resource Estimator (e3, 10%) | **NO-GO.** Lambda about 1.3 at the assumed 8e-3; at 1e-3, Lambda about 11 and d = 7, about 100,000 physical qubits, still slower than a laptop | Two-qubit error near 1e-3 so that Lambda >> 1, **and** an instance where the classical time exceeds shots x runtime |
| **Later (full FT)** | FTQC cost, and the scale curve against local search | Resource Estimator (e4, 0.1%), scale curve | **NO-GO.** 27,250 physical qubits and about 41 ms vs under 0.1 ms; fault-tolerant time exceeds local search at every N up to 100 | A crossover with local search in the scale curve, with solution quality shown at that size (not modelled here for N > 8) |

The verdict applies to this instance (8 assets), not to portfolio optimization in general.

### Could a hybrid reach a partial GO?

QAOA (p = 1, 2) proposes the starting split and local search finishes it. The table gives the probability that **one**
start reaches the optimum, as a mean of 10 instances. The rule was fixed before the run (`warm_start.py`): beat both
controls in at least 8 of 10 instances, at 12 and at 16 assets.

| Assets | Random start | QAOA, ideal | QAOA, noisy | Goemans-Williamson start | Noisy QAOA wins vs random | vs Goemans-Williamson |
|---|---|---|---|---|---|---|
| 8 | 0.323 | 0.343 | 0.328 | 0.524 | 6/10 | 1/10 |
| 12 | 0.057 | 0.057 | 0.057 | 0.351 | 6/10 | 1/10 |
| 16 | 0.017 | 0.016 | 0.017 | 0.258 | 6/10 | 2/10 |

**Still NO-GO.** QAOA at this depth is about as good as a random start, even without noise, so better hardware alone
would not change it. For each instance the better of p = 1 and p = 2 counts, which favors QAOA. Not tested: p > 2, more
than 16 assets, and the time each kind of start takes.

## Scale curve

`figures/scaling.png`: N = 8 to 100 assets, QAOA p = 2, same synthetic generator.

![Cost per layer vs number of assets](figures/scaling.png)

- Brute force passes the time of ONE fault-tolerant shot at N = 12-16 (timing noise moves it).
  That is exact enumeration, which nobody uses at that size. 20-start local search stays below
  the time of the 65 shots needed at N = 8 (held fixed, an optimistic floor) at every N.
  No crossover is claimed.
- Routed CZ count passes ~1 expected gate error (201 CZ at the layer-5 noise) from N = 12.
- The ZNE shot overhead model passes 10^6 from N = 12.
- Physical qubits (Resource Estimator, e4, 0.1%) go from 31k (N = 8) to 263k (N = 100). The curve
  models the rotation depth as p (edge colours + 1), which gives 16 at N = 8 instead of the 19 measured
  on the real circuit; that is why N = 8 shows 31,250 here and 27,250 in layer 7.
  T factories dominate.
- Brute force is measured up to N = 20 and extrapolated beyond. pytket routing is measured up to
  N = 48, and a power-law fit gives N = 64 and 100. Extrapolated points are hollow in the figure.

Error-correction figure (layer 6): `figures/stim_lambda.png`, logical error per round vs d
(Stim + PyMatching).

## Layer 7 vs published QAOA estimates

Assumptions differ (problem, qubit count, physical error rate, magic-state method and error
budget), so the numbers are not directly comparable.

| | This case (8 assets, p=2) | arXiv:2511.20947 | arXiv:2609.39922 |
|---|---|---|---|
| Problem | weighted MaxCut, 8 logical qubits, 44 rotations | p = 1 QAOA on 5-bit LABS, 5 qubits | depth-one QAOA, many sizes |
| Physical error | 1e-4 (e4) and 1e-3 (e3) | p = 1e-3, 7e-4, 5e-4 (SI1000 circuit noise) | 1e-3 (1 us cycle, 10 us reaction time) |
| Magic states | distillation factories | magic-state cultivation | cultivation or distillation, whichever needs fewer qubits |
| Error budget | 0.1% per shot (FTQC), 10% (EFTQC) | no fixed target (minimize total infidelity); break-even = QEC beats unencoded | eps_m + eps_L <= 0.1 per circuit; 1-hour time-to-solution cap |
| Headline | d = 5, 27,250 phys. qubits (e4); d = 11, about 258,000 at 1e-3 | break-even at d = 11, 2,517 phys. qubits (p = 1e-3); d = 9, 1,737 (p = 5e-4) | generic synthesis with cultivation exceeds the budget beyond n of about 42; distillation reaches about 62 |

Sources: arXiv:2511.20947 abstract, Sections 4.4 and 5.2, Table 2; arXiv:2609.39922 Appendix C and
Fig. 2. The code distance agrees (d = 11 at 1e-3); the totals differ by about 100x, mostly because our
estimate uses distillation factories. In our estimate and in arXiv:2609.39922, magic-state
production, not the data qubits, sets the machine size.

Related work for the whole method is in the [top-level README](../../../README.md#related-work).

## Assumptions

- Everything is simulated on a laptop CPU. The "Runs on" column describes a hybrid deployment;
  nothing ran on a QPU or GPU.
- The noise model is stated rather than taken from a device calibration: depolarizing 3e-4 (1q)
  and 8e-3 on each qubit after a two-qubit gate (about 1.6% per gate), plus 1.5% readout error. 8e-3 is a pessimistic assumption for current devices.
  The ZNE values are exact expectation values with no shot noise.
- Folding fix: the noisy device decomposes `Adjoint(SX)` before the noise model sees it, so folded
  SX-dagger gates would be noiseless. Both ZNE paths write SX-dagger = RZ(pi) SX RZ(pi).
- Stim uses the standard uniform circuit-level depolarizing model at one rate p, not our exact
  layer-5 model. At p = 8e-3 the surface code is barely below threshold (Lambda about 1.3), so the
  layer-7 estimates assume p = 1e-3 hardware.
- The Resource Estimator gets logical counts (8 qubits, 44 rotations = p(|E| + N) = 2(14 + 8),
  rotation depth 19 measured on the decomposed circuit, 8 measurements). It is not given a compiled
  Q# program. Its T-per-rotation count (14) is lower than PennyLane's gridsynth (57) mainly because
  of the synthesis cost model: per-rotation accuracy is similar (about 7.6e-6 vs 2.3e-6), but
  gridsynth costs about 3 log2(1/eps) T (about 51 even at the estimator's accuracy) while the
  estimator's built-in model costs about 0.53 log2(1/eps) + 5.3.
- 65 shots per solve come from the ideal P(opt) = 0.069 at N = 8, p = 2, and are held fixed for
  all N; this favours QAOA. The fault-tolerant runtime ignores training shots.
- Two ZNE overhead numbers answer different questions: about 16x shots (Richardson variance of the
  raw expectation) in Section 5.2, and about 2e3x at N = 8 in the horizon table and scale curve
  (a model that also divides by the damped signal).
- Seeds: data 7, local search 0, Stim 1.

## Known limitations / future work

From the independent review (2026-12-17):

- **Λ error bars.** The Λ fits have no error bars. The surface-code d = 7 point at p = 1e-3 has
  about 10 failures (about 30% Poisson error), so Λ ≈ 10 is uncertain by roughly ±30%. Stim is
  seeded (seed 1), but its counts can differ across Stim versions and CPUs: the 2026-12-17 run gave
  9 failures and Λ = 11.0, the 2026-12-18 runs (Linux and Colab) gave 10 failures and Λ = 10.2. The repetition
  code at p = 1e-3, d = 7 had 0 failures in 2.4M shots, so its fit uses d = 3 and 5 only; the
  d = 5 point has 3 to 4 failures, so its Λ (about 80 to 110) is an order of magnitude, not a measurement. Future work:
  bootstrap or Poisson error bars in `fit_lambda` and the figure, or more shots at 1e-3.
- **Scale-curve rotation depth.** The curve models rotation depth as p(χ' + 1) with a greedy edge
  colouring (16 at N = 8) while the real circuit has 19. Future work: calibrate the model to the
  measured 19/16 ratio.
- **ZNE overhead model.** The signal-damping model uses one global per-CZ fidelity (0.995) fitted
  at N = 8, so the 10^6x crossing from N = 12 is a model output, not a measurement.
- **Error-rate sensitivity.** The near-future NO-GO rests on Λ ≈ 1.3 at the assumed 8e-3 two-qubit
  error. A sensitivity point at 3e-3 would make the "today" horizon more representative of current
  devices.
- **Classical baseline for N > 8.** At N = 8 brute force and local search are both exact. Beyond
  N = 8 the scale curve compares time only, with no solution quality for local search or QAOA. A
  stronger baseline in the scale curve (Goemans-Williamson SDP, Burer-Monteiro, simulated annealing)
  is future work; `warm_start.py` compares quality with Goemans-Williamson starts up to N = 16.
- **Stim noise model.** Uniform circuit-level depolarizing (threshold about 0.7%), not SI1000.
- **Folding check.** The SX-dagger folding is verified indirectly (monotone folded values, floor
  at the random-split value, Mitiq and PennyLane ZNE agree to 7e-15). A direct unitary check of
  `native_inverses` would make it airtight.
- **Install cell on a fresh environment.** It worked in the Colab run above; not tested in a fresh virtualenv. NumPy is not
  pinned in the install cell; mitiq 1.1.0 declares numpy < 2.3 and cirq-core 1.6.1 declares
  pandas ~= 2.1, while this run used numpy 2.4.6 and pandas 3.1.2.
- **Routing determinism.** pytket routing is not fully deterministic between runs; CZ counts at
  N >= 32 can move by a few percent.
- **Spanish figure.** Row 6 of `pipeline_es.png` shows more precision ("Λ = 1,33 ... 10,2") than
  the English one ("1.3 ... 10"). Cosmetic.
- **Data.** Synthetic returns only; a real-market instance is future work.

## Files

- `pipeline.ipynb`: the executed tutorial (table of contents, one chapter per layer with a
  plain-words box, a check-your-understanding question and a summary, installation cell, references).
- `build_pipeline.py`: generates `pipeline.ipynb` (source of truth).
- `run_pipeline.py`: executes it in place with nbclient.
- `pipeline.py`: helpers (formulation check, baselines, PennyLane and pytket routing, noise model,
  ZNE with native folding, Mitiq bridge, error-injection QEC run, Stim memory experiments and the
  Lambda fit, Clifford+T counts, surface-code formula, Resource Estimator wrapper, scale instances,
  figures).
- `verdict.json`: machine-readable results (8 layers, 3 horizons), written by the notebook's
  last cell and validated against `../../../schema/verdict.schema.json`.
- `warm_start.py`: QAOA as a start for local search, with its pre-set rule; `warm_start.json`: its results.
- `qfin.py`: data model, triangle and random edge removal, QAOA circuits, encoded circuit.
- `figures/`: `pipeline.png`, `pipeline_es.png`, `scaling.png`, `stim_lambda.png`.
- `catalyst-demo/`: the companion Catalyst + JAX demo (triangle removal, repetition-code budget).

## Run

From the repository root, after the install steps in the [top-level README](../../../README.md#install):

```
cd cases/optimization/asset-split
python build_pipeline.py   # only if you changed the notebook source
python run_pipeline.py     # executes pipeline.ipynb in place
```

Or open `pipeline.ipynb` in Google Colab: its installation cell installs missing packages and
fetches the helper modules from the repository.

Pinned versions (last tested 2026-12-17 on python 3.11 and 2026-12-18 on python 3.13), numpy 2.4.6 to 2.5.3, pennylane 0.45.1,
pennylane-catalyst 0.15.0, jax 0.7.1, optax 0.2.9, pytket 2.18.6, mitiq 1.1.0, cirq-core 1.6.1,
stim 1.16.0, pymatching 2.4.0, qsharp 1.31.0, qdk 1.35.0. mitiq and cirq-core are installed with
`--no-deps`; mitiq also needs `--ignore-requires-python` on Python 3.13 (every release declares
< 3.13, but it is pure Python and runs fine).
