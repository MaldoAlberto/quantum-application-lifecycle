# Hardware check: do the reported errors of a device predict its result?

**Status: DRAFT. Nothing has been sent to hardware.** The rule is general: anyone with access to a device can use it.
The first run is planned on an IBM Heron processor, which the free IBM plan includes: [runs/ibm-heron.md](runs/ibm-heron.md).

## 1. Question

Our cases estimate the effect of noise from a few numbers: gate error, coherence times and gate times.
**Do those numbers, as the provider reports them, predict what the device really returns?**

This tests our estimates. It does not look for quantum advantage: a laptop finds the exact answer in less than a second.
**No result of this check changes a verdict; the case stays NO-GO.**

## 2. Circuits

A ring of 12 spins with 4 neighbours outside it: 16 spins, 16 couplings, field h = 1, time 1, all spins up at the start.
This shape fits heavy-hex and square lattices without SWAP gates, so different devices can run the same circuits. It is
not the 4x4 or 4x5 lattice of the case.

**What we measure: the energy per coupling**, the mean of ZZ over the couplings plus h times the sum of X over 16. The exact dynamics
keeps it at 1, so its exact value is known without any simulation. It needs two circuits, one measured in the Z basis and one in the X basis.

| Circuit | Steps | CZ, 1x noise (Z / X basis) | CZ, 3x noise (Z / X basis) | Noise-free energy |
|---|---|---|---|---|
| Easy | 4 | 96 / 128 | 288 / 384 | 0.966 |
| Hard | 16 | 480 / 512 | 1,440 / 1,536 | 0.998 |

The X-basis circuits have one more half layer of couplings. For 3x noise, each CZ becomes three CZ in a row, and the
compiler must not simplify them. Two more circuits prepare all 0 and all 1, to correct the readout of each qubit. Total: 10 circuits.

## 3. Prediction

`python predict.py <CZ error> <T1> <T2> <1-qubit gate time> <CZ time>` uses the averages over the chosen qubits. The model has
gate errors after each CZ and decoherence while a qubit waits. It has no crosstalk, coherent errors, leakage or drift, and
it treats decoherence as random Pauli errors.

The **noise factor k** is the one number that every device can share: k = 1 means that the device is as noisy as its own
data says, k = 2 twice as noisy, k = 0 noise-free.

## 4. Decision

`python analyze.py counts.json <the same five numbers>` corrects the readout and gives k from the energy of the hard circuit at 1x,
with a 95% bootstrap interval over shots.

| The whole interval of k is | Answer | What it means |
|---|---|---|
| between 0.75 and 1.25 | YES | On this device and day, the reported numbers predict the result |
| below 0.75, or above 1.25 | NO | Estimates made from reported numbers are too pessimistic, or too optimistic |
| across 0.75 or 1.25 | INCONCLUSIVE | Report it; do not choose the nearest answer |

If the measured value is outside the range from k = 0 to k = 4, the answer is NO and we report the value itself.

**Why the energy, and not the magnetization.** An earlier draft used the mean magnetization. In that quantity, phase noise
while qubits wait acts against gate errors and can hide them. Example, for a device that reports T2 = 205 us but really has
25 us: the magnetization gives k = 0.59, as if the device were *less* noisy than reported; the energy gives k = 1.40. In our model every
kind of noise lowers the energy.

**What it cannot tell.** One number does not say which noise is wrong: k = 1 can still hide weaker gate errors together
with stronger waiting errors. Relaxation towards 0 is modelled as a random error, although it can also raise the energy.

**Reported, but it decides nothing:** the magnetization (exact value +0.324), the easy circuits, the 3x circuits, and the
zero-noise extrapolation against the exact value.

## 5. Execution

- 10,000 shots per circuit, 100,000 in total, in 5 equal blocks that each contain all the circuits.
- Choose the qubits from the calibration data before the run, and do not change them after seeing results.
- Expected two-qubit gates: exactly those of Section 2. If the device needs more, publish a new prediction first.
- Turn off dynamical decoupling, twirling and any automatic error mitigation, or declare them in the run file.
- One submission. Repeat only if the job fails or returns incomplete data, and publish the reason and the partial data.

## 6. Before and after a run

**Before:** copy [runs/TEMPLATE.md](runs/TEMPLATE.md), fill it in, and publish it. The public commit is the proof of the order.
If the calibration changes before the job starts, keep the published prediction, and add the new one next to it.

**After:** publish the raw counts, the calibration data, the job date, the compiled circuits and the answer, whatever it is.

Known when this was written: simulations only. We tested the analysis with counts simulated by a different method, with readout error:

| Simulated device, compared with its reported data | k and interval | Answer |
|---|---|---|
| As reported | 0.95 (0.91 to 0.99) | YES |
| Gate errors 1.6 times larger | 1.34 (1.30 to 1.38) | NO |
| T2 of 25 us instead of 205 us | 1.33 (1.28 to 1.37) | NO |

## 7. Other devices

For other architectures we only publish **estimates**: trapped ions, neutral atoms and other superconducting devices are in
[ESTIMATES.md](ESTIMATES.md). We plan no runs on them.

The rule is still open to anyone who has access. Devices with other gates need their own prediction first, because `predict.py`
assumes two CZ per coupling and parallel gates. [Open an issue](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=challenge-a-result.yml)
before you run, so that the prediction is public first.
