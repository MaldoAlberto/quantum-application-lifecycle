# Fraud detection with features measured on hardware: rule written before submission
Written 2026-12-28T16:11:41Z.
- Circuit proj-line-r2-k6, 1,000 shots per basis, ibm_kingston, qubits 55, 59, 75, 74, 73, 79 (the line accepted in the pilot), no wait between shots, no mitigation.
- Measured on hardware: every quantum feature used, that is the training rows of subsamples 0 to 3, the doubtful 1% of validation and the doubtful 1% of test. Random order over the jobs (seed 0).
- Classical: XGBoost, SVM on the measured features, logistic regression that joins both scores. Bandwidth and C of each subsample were already chosen on validation in simulation. Nothing is tuned with hardware data.
- Question 1, does the simulation hold? Yes if |mean PR-AUC hardware - mean PR-AUC of the ideal kernel| <= 0.005, same 4 subsamples.
- Question 2, does it beat the classical second stages? Yes only if the mean gain is above 0 and it wins 4 of 4 subsamples, against logistic regression and also against RBF-SVM.
- Limits: 4 subsamples, not 8, to save free QPU time, so this does not replace the 7-of-8 rule. The test set was used before. One device, one day.
- If a job fails, only complete data are analysed and the failure is reported.
