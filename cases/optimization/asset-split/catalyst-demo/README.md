# Companion: QAOA asset split with Catalyst + JAX, triangle removal, and a QEC budget check

The earlier, shorter demo behind the asset-split case. It uses the same problem and the same
`qfin.py` helpers (one level up, in the case directory).

- `qml.qjit` (Catalyst) compiled QAOA + `catalyst.value_and_grad` + optax Adam, timed against a
  non-qjit QNode.
- Triangle removal (TR) in the phase operator: arXiv:2402.18412 (Wilkie, Gaidai, Ostrowski,
  Herrman). Control: remove the same number of random edges (cf. arXiv:2205.00118). Every variant
  is scored on the full Hamiltonian at p = 1..3. Brute force gives the optimum.
- QEC budget: 3-qubit bit-flip repetition code. Logical ZZ is one physical IsingZZ. The logical
  mixer is exp(-i b XXX). There is one syndrome round per layer, using mid-circuit measurement and
  `qml.cond` under `qml.qjit`. Counts come from `qml.specs`.
- Encoded 4-asset run (20 physical qubits). It matches the unencoded result and corrects an
  injected X error.

## Results (this run)

| p | full | TR | random removal (10 seeds) |
|---|------|----|---------------------------|
| 1 | 0.852 | 0.845 | 0.825 ± 0.020 |
| 2 | 0.887 | 0.859 | 0.854 ± 0.026 |
| 3 | 0.914 | 0.864 | 0.870 ± 0.030 |

On this instance TR is not a clear win over random removal. It is slightly above the random mean
at p = 1 and 2, and below it at p = 3. Unencoded, TR saves 28.6% of 2-qubit gates. Under the
repetition code it saves only about 8%, because the mixer, encoding and syndrome extraction make up
about 71-74% of the 2-qubit gates.

## Caveats

- The data is synthetic and the instances are small.
- The bit-flip code protects against X errors only.
- The simulation is noiseless.
- TR is a greedy variant and may not pick the same edges as the paper.
- Known issue: in Catalyst 0.15, wrapping the QNode in a Python lambda before
  `catalyst.value_and_grad` crashes the compiler for p >= 2. The code therefore differentiates the
  QNode directly.

## Files and run

- `demo.ipynb`: executed notebook with outputs.
- `build_notebook.py`: generates `demo.ipynb`.
- `run_notebook.py`: executes it with nbclient and strips the harmless macOS linker warning.
- `figures/`: `graph.png`, `approx_ratio.png`, `qec_budget.png`.

```
cd cases/optimization/asset-split/catalyst-demo
python build_notebook.py   # only if you changed the notebook source
python run_notebook.py     # about 4 min on a laptop
```

Tested with pennylane 0.45.1, pennylane-catalyst 0.15.0, jax 0.7.1, and optax 0.2.9.
