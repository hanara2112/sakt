
# Evaluation Metrics Explained

These are common evaluation metrics for probabilistic classifiers (where predictions are probabilities rather than just hard labels).

---

## 1. AUC (roc_auc over masked steps)

- **Definition:**Area Under the ROC Curve (AUC) measures how well the model separates positives from negatives.ROC plots True Positive Rate (TPR) vs False Positive Rate (FPR) across thresholds.
- **Interpretation:**

  - AUC = 1 → perfect separation
  - AUC = 0.5 → random guessing
  - AUC < 0.5 → worse than random
- **Note on "masked steps":**
  Sometimes you only evaluate on relevant steps (e.g., non-padded tokens in sequences). AUC is computed only over those.

---

## 2. Accuracy (p > 0.5)

- **Definition:**Convert predicted probability \(p\) into a binary label:\[
  \hat{y} = \begin{cases}1 & \text{if } p > 0.5 \\ 0 & \text{otherwise}\end{cases}
  \]Accuracy = fraction of correct predictions.
- **Interpretation:**

  - Easy to understand.
  - Sensitive to class imbalance.
  - Assumes 0.5 threshold is optimal, which may not hold.

---

## 3. Brier Score

- **Definition:**Mean squared error between predicted probabilities and true labels:\[
  \text{Brier Score} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2
  \]where \(p_i\) = predicted probability, \(y_i \in \{0,1\}\).
- **Interpretation:**

  - Lower is better (0 is perfect).
  - Captures both accuracy and calibration.
  - If a model predicts 0.9, it should be correct ~90% of the time.

---

## 4. ECE (Expected Calibration Error, 10-bin)

- **Definition:**Measures how well predicted probabilities reflect true correctness.

  Steps:

  1. Divide predictions into **10 bins** by confidence (e.g., 0–0.1, …, 0.9–1.0).
  2. For each bin, compute:
     - Accuracy = fraction correct
     - Confidence = average predicted probability
  3. Compute weighted difference:
     \[
     \text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \, \big|\text{acc}(B_b) - \text{conf}(B_b)\big|
     \]
- **Interpretation:**

  - ECE = 0 → perfectly calibrated.
  - Higher ECE → more over/under-confidence.

---

## 5. Per-difficulty Accuracies

- **Definition:**Accuracy computed separately by difficulty levels (e.g., "easy", "medium", "hard").
- **Interpretation:**

  - Reveals if the model is robust across difficulty levels.
  - Drop in accuracy on hard cases shows limitations.
  - Useful for fairness and robustness checks.

---

## ✅ Summary Table

| Metric                              | Type                | Captures                                          | Limitation                                 |
| ----------------------------------- | ------------------- | ------------------------------------------------- | ------------------------------------------ |
| **AUC**                       | Ranking             | Discrimination (can model rank positives higher?) | Ignores calibration                        |
| **Accuracy (p>0.5)**          | Classification      | % correctly classified                            | Threshold dependent, ignores probabilities |
| **Brier Score**               | Proper scoring rule | Accuracy + calibration                            | Less intuitive                             |
| **ECE (10-bin)**              | Calibration         | Alignment of confidence with accuracy             | Bin size affects result                    |
| **Per-difficulty Accuracies** | Stratified accuracy | Robustness across input complexities              | Requires difficulty labels                 |
