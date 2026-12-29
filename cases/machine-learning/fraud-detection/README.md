# Machine learning / Fraud detection: one application, eight layers

> Score card transactions for fraud with a quantum kernel (QSVM), and decide, for today's devices,
> early fault tolerance and full fault tolerance, whether the QPU is worth booking.

**Status:** last tested 2026-12-28. `pipeline.ipynb`: 63 cells, 0 errors, 3 to 14 min on a
laptop, depending on its load; a busy laptop can pass the 10-minute guideline of CONTRIBUTING.md. Everything quantum is simulated or estimated, except the [hardware runs](#on-real-hardware).

## Two questions, two answers

| Question | Compared with | Answer today |
|---|---|---|
| **1. Does the quantum component work?** | chance, its own ideal version, the time limit | **Yes, in simulation and on one IBM device.** In simulation, validation PR-AUC is 0.717 (chance: 0.006; ideal: 0.722). On hardware, test PR-AUC as a second stage is 0.802, as the ideal kernel gives (4 subsamples), at about 47 ms per transaction without the queue ([details](#on-real-hardware)) |
| **2. Is it worth using a QPU?** | the best classical alternative | **No (NO-GO).** As a second stage it lifts XGBoost from 0.787 to 0.803, but logistic regression reaches 0.802, and a CPU can simulate the circuit |

Question 1 was added after seeing the results, so it is a description, not a pre-set test. The verdict in
`verdict.json` answers question 2.

![The 8-layer pipeline for this case](figures/pipeline.png)

Spanish version of the figure: [figures/pipeline_es.png](figures/pipeline_es.png).

## The problem

Public ULB credit-card fraud data: 284,807 transactions, 492 frauds (0.17%), features V1..V28
(already PCA-transformed by the data owner), Amount and Time. We split **by time** (train on the
first 56% of transactions, validate on the next 14%, test on the last 30%), so the test set is
"future" traffic with its natural imbalance (108 frauds in 85,442 rows). The main metric is
**PR-AUC** on that untouched test set, plus recall at precision 0.9 and the best F1. Accuracy is not
used: predicting "no fraud" everywhere scores 99.8%.

The quantum model: k PCA components (k = qubits), a fidelity kernel
K(x, x') = |<phi(x)|phi(x')>|^2 with a ZZ-type / IQP-style embedding (and an angle embedding as a
product-state control), and an SVM on the precomputed kernel. The quantum side is trained on
n_train = 400 rows with 80 frauds (20%, oversampled on purpose, stated); every model is scored on
the same full test set.

## Results per layer (main setting k = 4, n_train = 400)

| Layer | Tool | Number |
|---|---|---|
| 1 Formulation | pandas + scikit-learn PCA | time split; k = 4 PCA features explain 21.5% of the variance; 400 training rows |
| 2 Classical baseline | scikit-learn + XGBoost | PR-AUC 0.746 matched (k = 4, n = 400), 0.787 full; XGBoost 0.13 us per transaction batched, 0.11 ms one at a time |
| 3 Algorithm (ideal) | PennyLane fidelity kernel + SVC | QSVM IQP-style PR-AUC 0.740 [0.656, 0.811]; 92 support vectors |
| 4 Compilation | pytket | 92 CZ per kernel entry on a line at k = 4, 541 at k = 8 |
| 5 Noise + mitigation | Mitiq ZNE + PennyLane `default.mixed` | mean kernel error 0.613 noisy, 0.414 after ZNE (entry spread 0.035); 1,065 shots per entry |
| 6 Error correction | Stim + PyMatching | Lambda 10.8 at p = 1e-3, 1.32 at p = 8e-3 |
| 7 FT estimate | Microsoft Resource Estimator | 28,750 physical qubits (e4, 0.1%); about 3 s per transaction |
| 8 Decision | four checks per horizon on the selected variant | NO-GO on all three horizons |

### PR-AUC on the time-ordered test set

| k (qubits) | QSVM IQP-style (ideal) | QSVM angle (ideal) | best classical, same k and n_train | best classical, 30 features, full train |
|---|---|---|---|---|
| 2 | 0.750 | 0.740 | 0.749 | 0.787 (XGBoost) |
| 4 | 0.740 | 0.694 | 0.746 | 0.787 |
| 6 | 0.691 | 0.753 | 0.755 | 0.787 |
| 8 | 0.665 | 0.710 | 0.725 | 0.787 |

With 108 test frauds, the bootstrap 95% interval is about +-0.08 wide, so the matched rows are a
tie; the quantum model does not beat the matched classical models and stays below the full one.
Hyperparameters (bandwidth, C) are chosen on validation PR-AUC, never on the test set.

**Sanity check against prior work.** arXiv:2610.17027 reports classical PR-AUC about 0.750 under
QSVM-like limits (500 samples, 4 PCA features) and about 0.983 with full data. Our matched value
(0.746) agrees. Our full value (0.787) is lower because our split is time-ordered with a future
test window (their protocol differs); treat both as order-of-magnitude references only.

### Kernel concentration (IQP-style, variance of off-diagonal entries)

| k | bandwidth 1.0: mean / variance / shots per entry | bandwidth 0.1 (chosen): mean / variance / shots |
|---|---|---|
| 2 | 0.578 / 9.6e-2 / 154 | 0.864 / 6.9e-2 / 70 |
| 4 | 0.278 / 6.6e-2 / 206 | 0.847 / 7.7e-2 / 68 |
| 8 | 0.086 / 1.1e-2 / 641 | 0.819 / 8.2e-2 / 80 |
| 12 | 0.057 / 5.3e-3 / 916 | 0.798 / 8.4e-2 / 93 |

At bandwidth 1.0 the entries concentrate as k grows (shots needed rise). A small bandwidth avoids
it, but then the embedding acts close to a classical (near-linear) kernel, as analysed in the
bandwidth literature cited below.

### Compilation (pytket, CZ per kernel-entry circuit)

| k | line | ladder (degree 3) | all-to-all | depth (line) |
|---|---|---|---|---|
| 2 | 3 | 3 | 3 | 29 |
| 4 | 92 | 65 | 44 | 377 |
| 6 | 281 | 209 | 116 | 691 |
| 8 | 541 | 388 | 220 | 991 |
| 12 | 1,421 | 992 | 524 | 2,357 |

The noise model puts 0.8% on each qubit of a CZ (about 1.6% per CZ), so one error is expected after about 62 CZ: on
the line, only k = 2 is under it.
The angle embedding has 0 CZ (a product state, classically easy).

### Cost per transaction (k = 4, 92 support vectors)

| Horizon | Calculation | Seconds per transaction |
|---|---|---|
| QPU today | 92 entries x 1,065 shots x 24.6 us | 2.41 |
| Early FT (e3, 10%) | 92 x 68 shots x 0.62 ms | 3.85 |
| Full FT (e4, 0.1%) | 92 x 68 shots x 0.54 ms | 3.35 |
| XGBoost (full data) | measured | 1.3e-7 batched, 1.1e-4 single |

Building the training kernel (79,800 entries) takes about 0.6 h on today's device and 0.8 h
fault-tolerant, against 0.7 s to fit XGBoost on all 159,492 training rows.

## Variants: a hybrid second stage

XGBoost scores everything; the quantum model re-ranks the most suspicious 1%. Noise as stated, 1,000 shots per
circuit, mean of 8 training subsamples. `fid` = fidelity kernel (one circuit per support vector), `proj` =
projected kernel (3 circuits per transaction); `all` / `line` = entangled pairs; `r` = repeats; `k` = qubits.

| Variant | CZ | s per transaction | validation PR-AUC, ideal / noisy | Eligible | test PR-AUC | vs +logreg (wins) | vs +RBF (wins) |
|---|---|---|---|---|---|---|---|
| fid-all-r2-k4 | 92 | 8.32 | 0.720 / 0.688 | no | 0.795 | -0.0071 (0/8) | -0.0022 (2/8) |
| fid-line-r2-k4 | 22 | 2.1 | 0.718 / 0.707 | no | 0.798 | -0.0044 (0/8) | +0.0005 (4/8) |
| fid-line-r1-k4 | 10 | 1.07 | 0.720 / 0.712 | no | 0.799 | -0.0034 (1/8) | +0.0016 (3/8) |
| proj-all-r2-k4 | 51 | 0.0416 | 0.722 / 0.705 | yes | 0.799 | -0.0034 (0/8) | +0.0016 (4/8) |
| proj-line-r2-k4 | 12 | 0.0163 | 0.725 / 0.712 | yes | 0.801 | -0.0017 (1/8) | +0.0032 (5/8) |
| proj-line-r1-k4 | 6 | 0.0123 | 0.723 / 0.709 | yes | 0.799 | -0.0032 (1/8) | +0.0018 (5/8) |
| fid-line-r2-k6 | 38 | 2.67 | 0.717 / 0.698 | no | 0.800 | -0.0027 (1/8) | -0.0039 (0/8) |
| proj-line-r2-k6 | 20 | 0.0199 | 0.722 / 0.717 | yes | 0.803 | +0.0010 (6/8) | -0.0003 (3/8) |

XGBoost alone scores 0.787. The candidate, chosen on validation only, is **proj-line-r2-k6**. Its small gain over
logistic regression appears only with simulated noise: with the ideal kernel the gain is -0.0004, so read it as a tie.

Over 8 subsamples the original QSVM alone scores 0.718 +- 0.038, and logistic regression 0.735 +- 0.013.

### What the quantum part is made of

Selected variant, 6 qubits, 3 circuits x 1,000 shots per transaction. Each row splits a different total, so
shares from different rows must not be added. Computed by `resources.py`.

| Resource | Total | Share of each part | Source |
|---|---|---|---|
| Designed circuit | 34 gates | H 35%, RZ 35%, ZZ 29% | counted |
| Compiled circuit | 155 gates, depth 77 | RZ 54%, SX 34%, CZ 13% | counted |
| QPU time per transaction | 19.9 ms | gate layers 70%, readout and reset 30% | estimated, no queue |
| Error of the measured values, each source alone | mean squared | CZ 63%, finite shots 25%, readout 11%, one-qubit gates 0.1% | simulated |
| Compute time per incoming transaction | second stage on 1% of traffic | quantum 65%, XGBoost 35%, SVM 0.3% | QPU estimated, CPU measured |
| Physical qubits, early / full fault tolerance | 147,000 / 40,000 | T-state factories 99% / 98%, algorithm 1% / 2% | estimated |

CZ gates are 13% of the compiled gates but the largest source of error, so they are the first thing to reduce. Every
gate layer counts 60 ns here; many superconducting devices run RZ in software at no time cost, which would make
the gate share smaller.

### CPU, GPU and QPU: who does what

XGBoost and the final SVM run on the CPU. The quantum step can be simulated on a CPU or a GPU, or executed on a
QPU. Batch: the whole test period, 85,442 transactions, of which 907 reach the quantum step.

| Quantum step runs on | Time of the quantum step | Whole workflow | CPU | GPU | QPU | Source |
|---|---|---|---|---|---|---|
| CPU | 2.8 ms | 17 ms | 100% | 0% | 0% | measured |
| GPU | 1.5 ms | 15 ms | 90.2% | 9.8% | 0% | measured |
| QPU | 18 s | 18 s | 0.1% | 0% | 99.9% | QPU estimated, no queue |

![Time of the quantum step and share of each processor](figures/processors.png)

At 6 qubits the simulation is thousands of times faster than the estimated QPU time, because the QPU repeats each
circuit 1,000 times. The GPU (Apple M1) is about 2 times faster than the CPU for batches, and slower for a single
transaction (0.65 ms against 0.10 ms). Simulating all $2^k$ amplitudes doubles in cost with each qubit; this
circuit avoids that, because each output depends on at most 5 qubits. Measured times change with the machine and
its load. XGBoost was not tested on the GPU.

### Where, and from what point, would a QPU make sense?

**Where:** in the second stage, on the few doubtful cases and in batches. Scoring every transaction would take
about 28 minutes of QPU time; the 907 doubtful ones take 18 s.

**From what point:** when all four conditions hold at once.

| Condition | This case today |
|---|---|
| 1. The circuit cannot be simulated at a reasonable cost | No: 6 qubits, and each output depends on 5 |
| 2. The result beats the best classical option | No: a tie |
| 3. Noise does not erase the gain | Tolerated in simulation, but there is no gain to keep |
| 4. The total time, queue included, fits the problem | Fits only without the wait between shots (about 47 ms charged; 811 ms with the default wait); the queue is not included |

To find that point we also timed a **dense** circuit (all pairs), where every output depends on all qubits:

| Qubits | CPU | GPU | QPU (estimated) | CZ | Runs with no CZ error |
|---|---|---|---|---|---|
| 6 | 0.003 ms | 0.002 ms | 71 ms | 147 | 9.4% |
| 12 | 0.31 ms | 0.14 ms | 291 ms | 777 | 0.00038% |
| 20 | 100 ms | 58 ms | 608 ms | 2,290 | 1.1e-14% |

![Time per transaction and chance of a run without CZ errors](figures/crossover.png)

- **Time:** the QPU would become faster at about 23 to 24 qubits. This is extrapolated from 20, ignores noise, and
  is for one laptop (Apple M1); a larger GPU moves it up.
- **Noise comes first:** with the assumed 0.8% on each qubit (about 1.6% per CZ), half of the runs are free of CZ
  errors only up to 43 CZ. A dense 50-qubit circuit needs at least 4,900 CZ, so an error near 0.014% per CZ, about
  113 times lower. The first published version counted the error of one qubit only and said 57 times,
  which was wrong.
- A run with an error is not always useless, and mitigation helps at the price of more shots. Read this as a
  warning, not a hard limit.

### Do more qubits help?

Exploratory follow-up of the selected design (projected, line, 2 repeats), run on 2026-12-22 after the selection.
The classical second stages get the same k features. The candidate is unchanged.

| k | CZ | ms per transaction | test PR-AUC, ideal / noisy | ideal vs +logreg (wins) | ideal vs +RBF (wins) | noisy vs +logreg (wins) | noisy vs +RBF (wins) | Quality check |
|---|---|---|---|---|---|---|---|---|
| 4 | 12 | 16 | 0.802 / 0.801 | -0.0009 (3/8) | +0.0041 (6/8) | -0.0017 (1/8) | +0.0032 (5/8) | fail |
| 6 | 20 | 20 | 0.802 / 0.803 | -0.0004 (3/8) | -0.0017 (1/8) | +0.0010 (6/8) | -0.0003 (3/8) | fail |
| 8 | 28 | 23 | 0.803 / 0.802 | +0.0040 (5/8) | +0.0017 (2/8) | +0.0029 (3/8) | +0.0006 (2/8) | fail |
| 10 | 36 | 27 | 0.802 / 0.797 | -0.0005 (3/8) | +0.0041 (5/8) | -0.0047 (0/8) | -0.0002 (4/8) | fail |
| 12 | 44 | 31 | 0.801 / 0.798 | +0.0003 (4/8) | +0.0033 (5/8) | -0.0033 (1/8) | -0.0003 (2/8) | fail |

No size passes. More qubits do not make this circuit hard to simulate either: each measured value depends on at
most 5 qubits, whatever k is, so a CPU can compute it. A harder circuit also needs more depth or connections.

## Verdict per horizon

The verdict applies to this setup (ULB data, time split, n_train = 400), not to quantum machine learning in
general. It refers to the selected variant.

| Horizon | Quality | Noise | Latency (< 0.1 s) | Needs a QPU | Verdict |
|---|---|---|---|---|---|
| today | fail | pass | pass | fail | **NO-GO** |
| near-future | fail | pass | fail | fail | **NO-GO** |
| later | fail | pass | fail | fail | **NO-GO** |

PARTIAL-GO means every check passes except "needs a QPU". It would take a second stage that beats both classical
second stages in at least 7 of 8 subsamples. A GO also needs a circuit that a CPU cannot simulate.
"Needs a QPU" counts the qubits each circuit output depends on (5 here) and asks for more than 30. This is
necessary, not proof of hardness. The first published version counted all qubits, which is wrong for this circuit.

All times assume one copy of the circuit at a time. With 8 copies in parallel (about 1.2 million physical qubits)
the near-future horizon would pass the latency check, and with 7 copies (about 280,000) the later one would. The
verdict would still be NO-GO, because of quality.

## Why keep estimating after a NO-GO

- **It avoids spending QPU time on the wrong design.** Evaluating the first design in full needs about 520,000
  circuits and 3.6 hours of QPU time; the selected variant needs about 5,100 circuits and 34 seconds.
- **It names the blocker.** It was time (8.3 s per transaction); at an estimated 0.02 s (about 0.05 s on hardware), it is now quality.
- **It shows that better hardware alone is not enough.** With full error correction the estimate is 0.67 s per
  transaction: fewer errors, but each shot is slower.
- **It makes the decision repeatable.** When the model, the hardware or the problem changes, run the same checks.

QPU times are estimates without queue or job overhead. They do not show that a QPU will be useful here; they
say what would have to change.

## Scale curve

`figures/scaling.png`: PR-AUC, kernel concentration and compiled CZ vs k; circuits, time per
transaction and training time vs n_train (100 to 100,000).

![Quality, concentration, circuit cost and time vs k and n_train](figures/scaling.png)

- Training needs n(n-1)/2 kernel circuits; scoring needs one circuit per support vector (0.23 n here).
- Time per transaction grows linearly with n_train on every horizon; XGBoost latency does not.
- The support-vector fraction and the shots per entry are measured at n = 400 and held fixed for
  other n (stated as extrapolated in `verdict.json`).

Noise study figure: `figures/noise_kernel.png` (45 kernel entries: ideal vs noisy vs ZNE).

## Prior art

Performance of quantum kernels on this exact data set has already been benchmarked. This case
reproduces the matched comparison as a sanity check, then adds what those papers do not focus on:
compilation, mitigation shots, error-correction and fault-tolerant cost **per transaction**, the
scaling with data and qubits, latency against real-time scoring, and a verdict per hardware
horizon.

- arXiv:2610.17027, "Benchmarking Quantum Kernel SVMs for Credit Card Fraud Detection: Performance
  Realities Under NISQ Constraints": QSVM with angle, ZZ-type and IQP encodings vs classical
  models under matched samples and features, on the same data. Best quantum PR-AUC 0.730 simulated, 0.62 on
  quantum hardware.
- arXiv:2608.15718, "Quantum Kernel k-Means for Credit-Card Fraud Detection: A Controlled Benchmark
  on Real Transaction Data": ULB data, 2-12 qubits, budget-matched baselines, no robust advantage.
- arXiv:2208.01203, Kyriienko and Magnusson: unsupervised quantum kernel (one-class SVM) for
  fraud detection, simulated up to 20 qubits. It reports better average precision than equivalent classical
  kernels, growing with system size (15% at 20 qubits). Our case does not test that setting: it is supervised,
  uses at most 8 qubits, and compares with XGBoost.
- arXiv:2403.07059, Bowles, Ahmed and Schuld, "Better than classical? The subtle art of
  benchmarking quantum machine learning models": classical baselines beat prototypical quantum
  models on small data sets.
- arXiv:2208.11060, Thanasilp, Wang, Cerezo and Holmes, "Exponential concentration in quantum
  kernel methods".
- arXiv:2111.05451, Shaydulin and Wild, "Importance of Kernel Bandwidth in Quantum Machine
  Learning".

## On real hardware

**On real hardware** (2026-12-28, `ibm_kingston`, IBM Heron r2, 6 qubits, 1,000 shots, no error mitigation). The rules were
written before each submission: `hardware/PROTOCOL-pilot.md` and `hardware/PROTOCOL-detection.md`.

**Pilot.** 40 transactions, 120 circuits. Error of the measured values (RMS): 0.039, against 0.064 expected from our noise
model and a limit of 0.095. **Accepted.**

**Detection.** Every quantum feature of 4 training subsamples, the doubtful 1% of validation and the doubtful 1% of test
was measured: 2,813 transactions.

| Second stage after XGBoost | Test PR-AUC, mean of 4 | Hardware kernel wins |
|---|---|---|
| None | 0.7866 | 4 of 4 |
| Logistic regression | 0.8023 | 2 of 4 |
| RBF-SVM | 0.8035 | 0 of 4 |
| Quantum kernel, ideal | 0.8025 | |
| **Quantum kernel, hardware** | **0.8019** | |

- **Does the simulation hold?** Yes: the difference is 0.0006 and the limit was 0.005.
- **Does it beat the classical second stages?** No. It had to win 4 of 4 against both.
- **Time.** About 47 ms per transaction charged without the wait between shots, and 811 ms with the default wait (250 us).
  Our estimate was 20 ms. The queue and the start of each job are not included.
- **Limits.** 4 subsamples instead of 8, one device, one day, one line of qubits, and a test set that was already used.

The verdict stays NO-GO.

**Compare it yourself.** The notebook reads `hardware/results.json` in Section 8.3 and prints it next to the simulation. It is optional:
without the file, the notebook skips that comparison. To compare another device, use a file with the same fields. The
file has aggregated results only, because the measured values of each transaction derive from the original data. The scripts that
sent the circuits are not included; `python variants.py pilot <directory>` writes the pilot circuits as OpenQASM.

## Known limitations

- **One time split.** Section 8.3 repeats the training subsample 8 times, but all 8 share one test set, and
  the cascade combiner is fitted on 24 validation frauds. Eight variants were compared: small gains can be chance.
- **Small quantum training set.** n_train = 400 (simulation and circuit-count limit). The
  classical full model uses all 159,492 training rows; that asymmetry is the point of the
  comparison, not a flaw to hide.
- **Noise model** is uniform and not calibrated to any device. `variants.py` lumps it per layer; against
  gate-level simulation the selected circuit differs by 0.008 on average (3 inputs).
- **ZNE without shot noise.** Mitigated values are exact expectation values; the shot overhead is
  computed from the Richardson weights.
- **No classical surrogate check.** A random-Fourier-feature or dequantized surrogate of the
  kernel is not run here (the angle kernel has a closed form, checked to 1e-15).
- **Fault-tolerant estimate from logical counts**, not a compiled program; shots per entry held
  at the ideal value.
- **Latency budget** of 100 ms per transaction is an order-of-magnitude assumption.

## Learn by questioning it

Each chapter of the notebook opens with a question about the reader's own problem. The section "Question this demo"
has open questions and criteria, with no answer key. An AI assistant can help with the general part; the concrete
part (data, costs, limits, decision) belongs to the reader.

## Data license and citation

Contains information from [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB), which is made
available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
The contents are under the [Database Contents License (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/). The data is not included in this
repository. The authors ask users to cite their work, starting with: Dal Pozzolo, Caelen, Johnson and Bontempi,
"Calibrating Probability with Undersampling for Unbalanced Classification", IEEE CIDM, 2015. The full list is
on the dataset page.

## Files

- `pipeline.ipynb`: the executed tutorial (table of contents, one chapter per layer with a
  plain-words box, a check-your-understanding question and a summary, wrap-up, references).
- `build_pipeline.py`: generates `pipeline.ipynb` (source of truth).
- `run_pipeline.py`: executes it in place with nbclient.
- `pipeline.py`: helpers (data loading, time split, PCA, metrics, classical baselines, embeddings
  and fidelity kernel, QSVM, pytket circuits and routing, noise model, Mitiq bridge, Stim memory
  experiment, Resource Estimator wrapper, timing model, figures).
- `processors.py`: the quantum step on a CPU and a GPU (needs `mlx`); `processors.json`: its results.
- `crossover.json`: times of the dense circuit up to 20 qubits (`python processors.py crossover crossover.json`).
- `resources.py`: composition and share of each resource of the selected variant.
- `variants.py`: the 8 variants, the pre-set rules and the pilot circuits. `variants.json`: its results.
  `more_qubits.json`: the follow-up with 8, 10 and 12 qubits.
- `hardware/results.json`: aggregated results of the runs on an IBM device. The rules written before each run are in the same folder.
- `verdict.json`: machine-readable results (8 layers, 3 horizons), written by the notebook's last
  cell and validated against `../../../schema/verdict.schema.json`.
- `figures/`: `pipeline.png`, `pipeline_es.png`, `scaling.png`, `noise_kernel.png`,
  `processors.png`, `crossover.png`.

## Run

From the repository root, after the install steps in the [top-level README](../../../README.md#install),
plus `scikit-learn`, `xgboost`, `pandas` and `kagglehub`:

```
cd cases/machine-learning/fraud-detection
python build_pipeline.py   # only if you changed the notebook source
python run_pipeline.py     # executes pipeline.ipynb in place
```

The data (about 150 MB) is downloaded by `kagglehub` (dataset `mlg-ulb/creditcardfraud`; a Kaggle
account may be needed). To reuse an existing download, set `KAGGLEHUB_CACHE` to its cache folder
before running; otherwise it goes to `data/kagglehub/` here, which git ignores. Never commit the data.

Pinned versions (last tested 2026-12-23): python 3.11, numpy 2.4.6, pandas 3.1.2,
scikit-learn 1.9.1, xgboost 3.2.0, pennylane 0.45.1, pytket 2.18.6, mitiq 1.1.0, cirq-core 1.6.1,
stim 1.16.0, pymatching 2.4.0, qdk 1.35.0.
