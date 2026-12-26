# Run: IBM Heron

**Status: planned. Not submitted.** Follows [RULE.md](../RULE.md).

## Why this device first

The free IBM plan gives up to 10 minutes of processor time every 28 days, and its devices include Heron processors
(checked on 2026-12-26). Others can repeat the check without paying. Their heavy-hex lattice contains our ring.

## Example prediction, not the final one

From published medians of a Heron r2 (arXiv:2611.14114): CZ error 0.183%, T1 253 us, T2 205 us, gates of 32 and 68 ns.

| Energy per coupling | Noise-free | k = 0.75 | **k = 1** | k = 1.25 |
|---|---|---|---|---|
| Hard, 1x | 0.998 | 0.858 | **0.816** | 0.776 |

The final prediction needs the data of the chosen qubits on the day of the run.

## Before the run (publish this first)

| Item | Value |
|---|---|
| Who runs it | |
| Provider, device and access plan | IBM, Heron processor, free plan; device to choose |
| Qubits, in the order of spins 0 to 15 | |
| Calibration date and time | |
| Average over those qubits and links: CZ error, T1, T2, 1-qubit gate time, CZ time | |
| Predicted energy, hard circuit, 1x (k = 1), and values for k = 0.75 and k = 1.25 | |
| Compiled two-qubit gates: easy and hard, 1x and 3x, Z and X basis | |
| Mitigation or suppression that stays on | None planned |
| Expected cost or usage, and the maximum allowed | No payment; maximum 5 minutes of the free allowance |
