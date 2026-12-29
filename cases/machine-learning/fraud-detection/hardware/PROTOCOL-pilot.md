# Fraud pilot on hardware: rule written before submission
Written 2026-12-28T15:57:17Z, before any job was sent.
- Circuits: 120 = 40 training transactions (20 frauds) x 3 bases, 6 qubits, 20 CZ, made by `variants.py pilot`. 1,000 shots each.
- Device: ibm_kingston (Heron r2), qubits 55, 59, 75, 74, 73, 79: the line with the highest predicted no-error probability in today's calibration (0.915), chosen before any result.
- No error mitigation, no twirling, no dynamical decoupling, no readout correction.
- Decides: job A, default wait between shots (250 us). Accept the noise model if RMS(device - ideal) <= 0.0953, which is 1.5 x the model's RMS (0.0635). This criterion was already in variants.py.
- Does not decide: job B, the same circuits with no wait between shots, to measure time. Reported whatever it gives.
- Not tested: PR-AUC or any advantage. 40 selected transactions cannot show that.
