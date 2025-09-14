### Evaluation Matrix — Metrics Used in SAKT Experiments

| Metric | What it measures | Range | Better when | How it’s computed (brief) | Strengths | Caveats |
|---|---|---|---|---|---|---|
| Accuracy (`val_acc`) | Fraction of correct predictions after thresholding p>0.5 | 0–1 | Higher | Mean of 1[p>0.5 equals label] on validation (t≥1 only) | Simple, interpretable | Threshold- and prevalence-sensitive; ignores calibration
| ROC AUC (`val_auc`) | Ranking quality: probability a random positive is ranked above a random negative | 0–1 | Higher | Area under ROC using predicted probabilities | Threshold-independent; robust to class imbalance | Requires both classes present; doesn’t reflect calibration
| Brier Score (`val_brier`) | Mean squared error of predicted probabilities | 0–1 | Lower | Mean (p−y)^2 over validation (t≥1) | Captures both accuracy and calibration | Affected by class prevalence; harder to interpret alone
| Expected Calibration Error (`val_ece`) | Calibration gap between confidence and accuracy | 0–1 | Lower | Bin p into K bins, average |predicted confidence − empirical accuracy| | Direct view of calibration | Depends on binning; not a proper scoring rule
| Per-difficulty Accuracies (`acc_easy/medium/hard`) | Accuracy within each difficulty stratum | 0–1 | Higher | Same as accuracy but computed per difficulty | Reveals stratified performance/fairness | Still thresholded; different base rates across strata
| Validation Loss (`val_loss`) | BCE objective on validation (masked at t=0) | ≥0 | Lower | Mean BCE over t≥1 | Matches training objective; smooth | Not directly interpretable to stakeholders

Notes:
- All validation metrics mask the first time-step (t=0) to avoid label leakage.
- AUC is undefined if only one class appears in validation; we return NaN in that case.
- Lower Brier and ECE indicate better-calibrated probabilities; combine with AUC to assess ranking vs calibration trade-offs.

### Snapshot from this run (sakt_exp1)

| Epoch | val_acc | val_auc | val_brier | val_ece | acc_easy | acc_medium | acc_hard |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.691 | 0.569 | 0.211 | 0.016 | 0.747 | 0.702 | 0.602 |
| 20 | 0.650 | 0.526 | 0.234 | 0.095 | 0.723 | 0.657 | 0.545 |

Interpretation:
- Early epochs show better ranking (AUC) and calibration (lower ECE/Brier). Over 20 epochs, validation metrics drift slightly (mild overfitting on synthetic data).
- Accuracy ordering is consistent: easy > medium > hard, which matches expectations.

See composite plots in this folder for trends:
- `acc_composite.png`: val and per-difficulty accuracies over epochs.
- `loss_auc_composite.png`: val loss vs AUC (two y-axes).
- `calibration_composite.png`: Brier and ECE over epochs.

