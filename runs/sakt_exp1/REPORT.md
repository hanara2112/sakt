### Personal Adaptive Learner — SAKT + Embeddings: Experiment Report (sakt_exp1)

#### Problem

Select the right difficulty of questions (easy/medium/hard) adaptively while modeling a learner’s evolving mastery from sequences of interactions. We need a state estimator that captures temporal dependencies and content characteristics, and metrics that quantify prediction quality and calibration.

#### Method

- Backbone: Self-Attentive Knowledge Tracing (SAKT)
  - Inputs per step: item id, difficulty, previous-step correctness, time gap, and fixed text embedding of the current question (MiniLM 384-d).
  - Architecture: item/difficulty/prev-correct/time embeddings + projected text embedding → causal self-attention → probability of correctness at each step.
  - Leakage fix: predict step t using history up to t−1; t=0 masked in loss/metrics.
- Text embeddings: sentence-transformers/all-MiniLM-L6-v2; cached to `data/emb_cache_minilm.json`.
- Data: `data/2nd Grade Math Questions.json`; synthetic sequences generated for offline training/eval with difficulty-dependent base correctness.
- Metrics (validation): accuracy, AUC, Brier score, Expected Calibration Error (ECE), per-difficulty accuracies.

#### Training setup 

- Command: `python -m pal.train_sakt --num_sequences 3000 --seq_len 50 --batch_size 64 --epochs 20 --out_dir runs/sakt_exp1`
- Device: auto (CUDA if available), optimizer: Adam (lr=1e-3), loss: BCE with masking, grad clip: 1.0.

#### Results (from training_log.csv)

- Early epoch example (epoch 1):
  - val_acc ≈ 0.691, AUC ≈ 0.569, Brier ≈ 0.211, ECE ≈ 0.016, acc_easy ≈ 0.747, acc_medium ≈ 0.702, acc_hard ≈ 0.602
- Late epoch example (epoch 20):
  - val_acc ≈ 0.650, AUC ≈ 0.526, Brier ≈ 0.234, ECE ≈ 0.095, acc_easy ≈ 0.723, acc_medium ≈ 0.657, acc_hard ≈ 0.545

Summary trends:

- Train loss decreases modestly, but validation accuracy and AUC drift slightly downward over epochs, with Brier/ECE worsening.
- Per-difficulty: easy>medium>hard throughout, as expected. Hard shows the lowest accuracy (~0.55), indicating the model finds difficult items most challenging to predict — consistent with a realistic gradient of item difficulty.

Interpretation:

- The monotone improvements you’d expect with more epochs aren’t present; instead, we see mild overfitting/instability on synthetic validation. This is plausible because the synthetic generator is simple and stationary while the model has capacity to memorize patterns in training sequences.
- Calibration: ECE grows from ~0.016 to ~0.096, indicating confidence drifts away from empirical accuracy over training; we could apply temperature scaling or early stopping.

#### Plots (in this folder)

- `train_loss.png`: gradual decline; no divergence observed.
- `val_loss.png` & `val_acc.png`: small fluctuations with slight degradation over time → suggests overfitting; consider early stopping.
- `val_auc.png`: slight downtrend from ~0.57 to ~0.53 → ranking power decreases with longer training.
- `val_brier.png`: increases modestly → worsening calibration/accuracy mix.
- `val_ece.png`: increases → calibration deteriorates with training.
- `acc_easy.png`, `acc_medium.png`, `acc_hard.png`: consistent ordering easy>medium>hard; magnitudes align with overall val_acc.

Overall, the plots “make sense” given the synthetic setup: harder questions are less predictable, and longer training begins to overfit. In a real deployment with richer signals, we’d expect more stable improvements.

#### Next steps / improvements

- Early stopping & checkpointing (monitor val_auc/val_loss).
- Regularization: dropout tuning, weight decay, smaller d_model, or sequence truncation.
- Better uncertainty: MC Dropout/ensembles to support Thompson Sampling for difficulty selection.
- Stronger features: concept tags, response time, more nuanced time-gap encoding.
- Policy integration: use SAKT state with Thompson Sampling to decide difficulty, targeting a desirable p(correct) band (e.g., 0.65–0.75).
- Calibration: post-hoc temperature scaling on validation.

#### Repro command

```
python -m pal.train_sakt --num_sequences 3000 --seq_len 50 --batch_size 64 --epochs 20 --out_dir runs/sakt_exp1
```

Artifacts written here:

- CSV: `training_log.csv`
- Plots: `train_loss.png`, `val_loss.png`, `val_acc.png`, `val_auc.png`, `val_brier.png`, `val_ece.png`, `acc_easy.png`, `acc_medium.png`, `acc_hard.png`

