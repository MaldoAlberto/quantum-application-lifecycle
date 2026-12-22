# Glossary

Terms used in the case notebooks (first case: [`cases/optimization/asset-split/pipeline.ipynb`](cases/optimization/asset-split/pipeline.ipynb)), in plain words. Chapter numbers point to where each term first matters.

**Approximation ratio** (Ch. 3). The average cut value QAOA returns divided by the best possible cut $C^*$. 1.000 means optimal on average.

**Brute force** (Ch. 2). Trying every possible answer. For $n$ assets there are $2^n$ splits, so it is instant at 8 and hopeless at 100.

**CPU+QPU loop** (Ch. 3). A classical optimizer on a CPU proposes circuit angles, the QPU returns measurement shots, and the CPU updates the angles. Variational algorithms such as QAOA run this way.

**Catalyst / `qml.qjit`** (Ch. 3). PennyLane's just-in-time compiler. It compiles the whole hybrid loop (circuit, gradient, optimizer step) once, so repeated runs are fast.

**Clifford gates** (Ch. 7). Gates such as H, S, CNOT and CZ that are cheap on an error-corrected machine. On their own they cannot make a universal quantum computer.

**Code distance $d$** (Ch. 6). The smallest number of physical errors that can cause an undetected logical error. Larger $d$ protects more and costs more qubits (about $2d^2$ per surface-code patch).

**Coupling map** (Ch. 4). Which pairs of physical qubits can run a two-qubit gate directly. A line, a sparse lattice, or all-to-all.

**Decoder** (Ch. 6). Classical software that reads the error-correction measurements (syndromes) and decides which correction to apply. PyMatching is one, based on minimum-weight perfect matching.

**Depolarizing noise** (Ch. 5). A simple noise model: with probability $p$ the qubit's state is replaced by a random one.

**EFTQC / FTQC** (Ch. 7). Early fault-tolerant and fully fault-tolerant quantum computing. EFTQC: few logical qubits, modest code distance, and an algorithm that tolerates some logical failure. FTQC: large codes and very low logical failure.

**Fidelity kernel** (fraud-detection case). A similarity between two data points: the probability that their quantum states overlap. Scoring one new point needs one circuit per support vector.

**Folding** (Ch. 5). Increasing noise on purpose by replacing a circuit $U$ with $U(U^\dagger U)^k$. The result is the same in theory but has $2k+1$ times the gate noise.

**PARTIAL-GO** (fraud-detection case). Every check of the verdict passes except that a CPU can still simulate the circuit: the method helps, but no quantum computer is needed.

**PR-AUC** (fraud-detection case). Area under the precision-recall curve. It rewards ranking the rare cases (frauds) first, so it suits very unbalanced data.

**Projected kernel** (fraud-detection case). A similarity built from single-qubit measurements ($X$, $Y$, $Z$) of each data point's state. Three circuit settings per point, whatever the training size.

**Support vectors** (fraud-detection case). The training points an SVM keeps to make predictions.

**Λ (Lambda), suppression factor** (Ch. 6). How many times the logical error drops each time the code distance grows by 2. $\Lambda > 1$ means the code is below threshold; $\Lambda \approx 10$ means each step is a big win; $\Lambda \approx 1$ means more qubits buy almost nothing.

**Logical qubit / physical qubit** (Ch. 6). A logical qubit is the protected qubit the algorithm sees; it is stored in many physical qubits, the noisy hardware ones.

**Magic state / T factory** (Ch. 7). T gates cannot be done directly in a surface code. Instead, special "magic" states are prepared in dedicated regions of the chip, by distillation (T factories) or, in newer schemes, by cultivation, and consumed one per T gate. Factories often dominate the qubit count.

**MaxCut** (Ch. 1). Split the nodes of a graph into two groups so the total weight of edges between the groups is as large as possible.

**Mid-circuit measurement** (Ch. 6). Measuring some qubits (ancillas) while the computation continues on others. Error correction needs it every round.

**Native gate set** (Ch. 4). The few gates a device actually runs, here {CZ, SX, RZ, X}. Every other gate is rewritten in these.

**QAOA** (Ch. 3). Quantum Approximate Optimization Algorithm. Alternates a cost layer and a mixer layer $p$ times; $2p$ angles are trained classically.

**Readout error** (Ch. 5). The chance that a qubit in 0 is read as 1, or the reverse.

**Repetition code** (Ch. 6). Stores one bit in several copies (000 / 111) and takes a majority vote. It corrects bit flips (X) but cannot see phase flips (Z).

**Resource estimate** (Ch. 7). How many physical qubits and how much time a fault-tolerant machine would need to run a given circuit.

**Richardson extrapolation** (Ch. 5). Fit a polynomial through results at noise scales 1, 3, 5 and evaluate it at 0.

**Routing** (Ch. 4). Inserting SWAP gates so that every two-qubit gate acts on qubits that are neighbours on the coupling map.

**Rotation synthesis** (Ch. 7). Approximating an arbitrary rotation with a sequence of Clifford and T gates. Higher accuracy needs more T gates (about $3\log_2(1/\epsilon)$ with gridsynth; cost models such as the Resource Estimator's are cheaper).

**Surface code** (Ch. 6). A 2D error-correcting code that detects both bit flips and phase flips using only nearest-neighbour gates. The leading candidate for fault tolerance.

**SWAP** (Ch. 4). A gate that exchanges two qubits' states. It costs three CNOTs (or CZs), so routing adds many two-qubit gates.

**T gate** (Ch. 7). The non-Clifford gate $\mathrm{diag}(1, e^{i\pi/4})$. Together with Clifford gates it makes any circuit, and it is the expensive part on a fault-tolerant machine.

**Threshold** (Ch. 6). The physical error rate below which making the code bigger reduces the logical error. About 1% for the surface code under simple noise models.

**Triangle removal (TR)** (Ch. 3). Dropping edges from the QAOA cost layer until the graph has no triangles. Fewer gates, slightly lower quality; scored on the full objective.

**ZNE (zero-noise extrapolation)** (Ch. 5). Run the circuit at several amplified noise levels (by folding) and extrapolate to zero noise. Costs extra circuits and shots; cannot see readout error.
