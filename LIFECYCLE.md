# The lifecycle in detail

This page describes each phase and layer without reference to a specific tool. The tools used in
each case are listed in that case's README. The goal of every layer is the same: produce **one
number** that the next layer uses and that the decision in layer 8 can check.

For an optional, more rigorous decision contract with uncertainty and evidence provenance,
see [Methodology v0.2 (draft)](METHODOLOGY.md). This extends the current method without
replacing the existing case verdict schema.

## Phase 1: Pre-QPU

Everything here runs on classical hardware. Most applications should be stopped or reshaped here,
before any QPU time is spent.

**Layer 1. Formulation.** Turn the business or science question into a cost function and then into
a qubit Hamiltonian or circuit. Check that the Hamiltonian's optimum equals the cost function's
optimum on small instances. Output: number of qubits, number of terms, and the encoding used.

**Layer 2. Classical baseline.** Solve the same instance classically, first exactly where possible,
then with the best practical heuristic. The baseline comes first, not last: without it, no quantum
number means anything. Output: optimum (or best known value), heuristic quality, and wall-clock time.

**Layer 3. Algorithm (ideal simulation).** Run the quantum algorithm on a noiseless simulator.
This is an upper bound on what any device can reach with this circuit. Output: solution quality
(for example the approximation ratio), success probability, and the number of shots needed.

**Layer 4. Compilation.** Compile to a native gate set and a limited connectivity. Routing adds
SWAPs, so the two-qubit gate count and depth grow. Output: routed two-qubit gate count and depth,
compared with the logical circuit.

## Phase 2: QPU

**Layer 5. Execution and error mitigation.** Run the compiled circuit under a stated noise model
(or on a device), then apply error mitigation such as zero-noise extrapolation and readout
correction. Output: noisy and mitigated solution quality, and the shot overhead that mitigation costs.

**Layer 6. Error correction.** Simulate a quantum error-correcting code at the relevant physical
error rate. The key number is how fast the logical error falls when the code distance grows
(the suppression factor Λ). Λ near 1 means the code barely helps; Λ much larger than 1 means each
step in distance buys a large reduction. Output: logical error per round versus distance, and Λ.

## Phase 3: Post-QPU

Post-QPU work is spread across layers 6 and 8: decoding the syndromes (layer 6), turning raw shots
into an answer (post-processing), and evaluating that answer against the classical baseline
(layer 8). Decoding has its own cost: it must keep up with the QPU in real time.

## Phase 4: Estimations and decision

**Layer 7. Fault-tolerant resource estimation.** From logical counts of the algorithm (logical
qubits, rotations, rotation depth, measurements), estimate code distance, physical qubits, magic
state production (T factories or cultivation) and runtime per shot for stated hardware
assumptions. Output: physical qubits, code distance, time per shot, and total time to solution.

**Layer 8. Decision per horizon.** Combine the numbers into a verdict for three horizons:

| Horizon | What decides it |
|---------|-----------------|
| **Today (NISQ)** | Mitigated quality vs the classical heuristic; routed gate count vs the expected-error budget; mitigation shot overhead |
| **Near future (early fault tolerance)** | Λ at the device error rate; cost of an early fault-tolerant machine with a relaxed error budget |
| **Later (full fault tolerance)** | Fault-tolerant physical qubits and time to solution vs the classical baseline, along a scale curve in problem size |

### The decision rule

A horizon gets a **GO** only if all of its checks pass:

1. **Quality.** The quantum answer, after noise and mitigation, is at least as good as the
   classical heuristic at a size where the heuristic is not already optimal.
2. **Cost.** The total quantum time (shots times time per shot, including mitigation overhead or
   fault-tolerant runtime) is below the classical time for the same quality.
3. **Feasibility.** The required hardware (gate count under the error budget, Λ well above 1,
   physical qubits) exists in that horizon.

Every NO-GO must name the number that would have to change for a GO. A verdict applies to the
instance studied; a scale curve (cost per layer versus problem size) shows whether and where a
crossover could happen. Extrapolated points are always labeled as such.

### Rules for honest numbers

- State every assumption next to the number it affects (noise model, error rate, error budget,
  shot count, synthesis cost model).
- Write "we did not find", never "first".
- Keep the classical baseline fair: use the best practical heuristic you can run, not only brute
  force.
- Label every extrapolated value.
