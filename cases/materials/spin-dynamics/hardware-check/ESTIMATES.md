# Estimates for other architectures

**These are estimates on paper. Nothing here has run on a device, and no run is planned beyond the first check on IBM Heron.**

The question: if each device behaves as its published numbers say, what would it return for the same problem? The problem is
the hard circuit of [RULE.md](RULE.md): 16 spins and 16 steps. **The exact energy per coupling is 1**, and the exact magnetization is +0.324.
Each device uses its own type of two-qubit gate. The values have no error mitigation.

<!-- TABLE:START -->
| Device | Architecture | Two-qubit gates | Shots without any error | Energy, all noise | Gate noise only | Waiting noise only | Magnetization | Gate time, 1,000 shots |
|---|---|---|---|---|---|---|---|---|
| IBM Heron r2 | superconducting, heavy-hex | 480 | 24% | 0.816 | 0.846 | 0.962 | +0.258 | 0.01 s |
| IBM Nighthawk r2 | superconducting, square | 480 | 17% | 0.781 | 0.831 | 0.938 | +0.247 | 0.011 s |
| IQM Emerald | superconducting, square | 480 | 0.3% | 0.523 | 0.686 | 0.768 | +0.203 | 0.01 s |
| Rigetti Cepheus | superconducting, chiplets | 480 | under 0.1% | 0.170 | 0.314 | 0.564 | +0.084 | 0.01 s |
| IonQ Forte | trapped ions, one chain | 240 | 3.0% | 0.708 | 0.809 | 0.876 | +0.262 | 4 min |
| Quantinuum Helios, fast noise only | trapped ions, moving | 240 | 46% | 0.896 | 0.963 | 0.929 | +0.284 | 41 min |
| Quantinuum Helios, slow noise added | trapped ions, moving | 240 | 1.5% | 0.767 | 0.963 | 0.795 | +0.324 | 41 min |
| Neutral atoms (laboratory) | neutral atoms, moving | 480 | 17% | 0.777 | 0.875 | 0.886 | +0.244 | not published |
<!-- TABLE:END -->

The table comes from `python estimates.py`. "Waiting" includes idle time and moves. Gate counts,
shots without any error and times are for the Z-basis circuit; the X-basis circuit is slightly longer.

## Read this first: a good result can be an accident

In this circuit, gate errors lower the magnetization, but phase noise raises it. The two can cancel. Helios with slow noise
shows it: the magnetization is +0.324, the exact value, although only 1.5% of the shots have no error.
**So a correct magnetization does not prove that a device works well.** In our model every kind of noise lowers the energy, so it is the
safer number to compare.

## What the estimates suggest

- **Noise is a blocker in every architecture here.** In the best case, fewer than half of the shots have no error.
- **The architectures differ in where they lose quality.** The superconducting devices lose most of it in the gates. The
  trapped-ion devices need half of the two-qubit gates here, and their slow gates or moves make waiting more important.
- **Better quality can cost time.** The estimate for 1,000 shots is about 0.01 s on the superconducting devices, and minutes on trapped ions.
- **None of them is needed here.** A laptop finds the exact answer for 16 spins in less than a second. The verdict of the case stays NO-GO.

This is not a ranking. The numbers come from different sources, dates and methods, and one of the devices is a laboratory system.

## Sources and assumptions

| Device | Published numbers used | What we assumed |
|---|---|---|
| IBM Heron r2, IBM Nighthawk r2, Rigetti Cepheus | Median CZ error, T1, T2 and gate times: arXiv:2611.14114 | Average qubits, no SWAP gates; for Cepheus, that the circuit fits across chips |
| IQM Emerald | Median CZ error, T1 and T2: same source | Gate times of a Heron r2, because the source gives none |
| IonQ Forte | Median gate errors, gates of 110 and 900 us: arXiv:2308.05071 (30-qubit configuration) | T2 = 1 s and T1 = 10 s, which Amazon Braket gives for the older IonQ Aria; one gate at a time |
| Quantinuum Helios | Two-qubit error 0.079%, memory error per layer, 55 ms per layer: arXiv:2511.05465 | The time was measured with 98 qubits, so 16 should take less. Slow noise is coherent; we treat it as random phase noise that grows over all the layers, which is a pessimistic case |
| Neutral atoms | CZ error 0.146% including atom loss, error per move: arXiv:2604.25987 | One move per layer; atom loss treated as a random error |

For all of them: random Pauli errors only, no crosstalk, no drift, perfect readout, and every two-qubit gate has the error of a full
entangling gate, although our angles are small. Times count gates and moves, not queue, reset or readout.
Dropping small terms in the simulation changes the values by up to about 0.003 in these rows.

**Not estimated:** analog neutral-atom devices and photonic devices. They do not run this circuit, so they need another method.

Better numbers for a device? [Open a review](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=challenge-a-result.yml) with the source.
