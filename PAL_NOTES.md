### PAL — Personal Adaptive Learner: End‑to‑End Notes (What I built and why)

#### 1) Goal and problem framing
- Build a personal adaptive learner that picks the right next question difficulty (easy/medium/hard) per learner.
- Core need: a state estimator that tracks mastery over time and generalizes across items, and metrics that measure both ranking quality and calibration for decision‑making.

#### 2) Data and features
- Source: `data/2nd Grade Math Questions.json` with fields like `id`, `question` (text), `difficulty ∈ {easy,medium,hard}`.
- Text representations: MiniLM sentence embeddings (384‑d) via `sentence-transformers/all-MiniLM-L6-v2`, cached at `data/emb_cache_minilm.json` so we don’t recompute.
- Per‑step model inputs:
  - `item_id` (question index), `difficulty` code (0/1/2)
  - Previous‑step correctness (shifted to avoid leakage)
  - Time gap before step (binned)
  - Question text embedding (projected to model dim)

#### 3) SAKT model (Self‑Attentive Knowledge Tracing)
- Code: `pal/sakt.py`
- Embeddings combined: item + difficulty + prev‑correct + time + projected text.
- Causal self‑attention (MultiheadAttention) + FFN + LayerNorm → output logits → sigmoid to get p(correct).
- Important: predict step t using only history up to t−1 (we shift correctness/time and mask t=0 in loss/metrics) to prevent label leakage.

#### 4) Training loop, early stopping, and calibration
- Script: `pal/train_sakt.py`
- Loss: BCE on steps t≥1; optimizer: Adam; gradient clipping 1.0.
- Early stopping: by `--early_metric` (default `val_auc`) with `--patience`.
- Temperature scaling: fit scalar T on validation logits each epoch to improve probability calibration (saves best model + best T).
- Minimal plots saved per run: `val_auc.png`, `val_acc.png`, `val_ece.png`, plus `acc_composite.png` and `loss_auc_composite.png`.

Run (example, item holdout + early stopping + calibration):
```bash
python -m pal.train_sakt \
  --num_sequences 3000 --seq_len 40 --batch_size 64 --epochs 30 \
  --out_dir runs/sakt_holdout_seed42 --seed 42 \
  --d_model 96 --dropout 0.3 --split_type item \
  --early_metric val_auc --patience 5
```

#### 5) Baseline: Half‑Life Regression (HLR)
- Code: `pal/hlr.py`, training script: `pal/train_hlr_baseline.py`
- Predicts recall probability from simple features (right/wrong counts, difficulty, spacing) with online updates.

Run:
```bash
python -m pal.train_hlr_baseline --num_sequences 3000 --seq_len 50 --batch_size 64 --epochs 20 --out_dir runs/hlr_exp1
```

#### 6) Evaluation metrics (what I actually look at)
- Val AUC (↑): ranking quality; critical for picking the next item/difficulty.
- Val Accuracy (↑): plain correctness (thresholded at 0.5); easy to interpret but ignores calibration.
- Val ECE (↓): Expected Calibration Error; lower means predicted probabilities match empirical accuracy.
- Also tracked: Brier (↓) and per‑difficulty accuracies (easy/medium/hard).

Why these three: AUC tells me if the model ranks well (vital for adaptive selection), Accuracy is sanity/familiar, ECE ensures probabilities are trustworthy.

#### 7) Plots and utilities
- From logs: `pal/plot_from_csv.py` → composites and heatmaps (also used earlier).
- Aggregate runs (mean±std over seeds): `pal/aggregate_runs.py`.
- Compare two runs: `pal/compare_models.py` (e.g., SAKT vs HLR).
- Diagnostics: `pal/diagnostics_eval.py` (confusion matrix, reliability diagram, probability histogram).
- One‑page scorecard (best epoch per model): `pal/scorecard.py`.

Examples:
```bash
# Aggregate mean±std across seeds
python -m pal.aggregate_runs --csvs runs/sakt_holdout_seed42/training_log.csv runs/sakt_holdout_seed43/training_log.csv runs/sakt_holdout_seed44/training_log.csv --out_dir runs/sakt_holdout_agg --label SAKT_holdout

# Compare SAKT vs HLR on a run
python -m pal.compare_models --runA_csv runs/sakt_exp1/training_log.csv --runB_csv runs/hlr_exp1/training_log.csv --out_dir runs/compare_sakt_hlr --nameA SAKT --nameB HLR

# Best‑epoch scorecard (AUC/Acc up, ECE down)
python -m pal.scorecard --sakt_csv runs/sakt_exp1/training_log.csv --hlr_csv runs/hlr_exp1/training_log.csv --out runs/scorecard_exp1.png
```

#### 8) What the results tell me (current synthetic setup)
- Accuracy: SAKT ≈ HLR (similar on this toy data; SAKT can drop if trained too long → use early stopping).
- AUC: SAKT > HLR (e.g., ~0.57 vs ~0.50), so SAKT ranks better → more useful for adaptive question selection.
- Calibration: with temperature scaling, SAKT’s ECE is low (good); HLR is poorly calibrated in our run.
- Per‑difficulty: easy > medium > hard as expected; harder items are less predictable.

Bottom line: keep SAKT for PAL (ranking + calibration), keep HLR as a simple baseline.

#### 9) Policy‑level decision making (what comes next)
- Use SAKT state to drive difficulty selection via Thompson Sampling (contextual bandit) targeting a desirable success band (e.g., p(correct)∈[0.65,0.75]).
- Reward can combine correctness, challenge‑zone bonus, and spacing bonus; we already have scaffolding from earlier HLR bandit code (now in `pal/legacy/`).

#### 10) Repro cheat‑sheet
- Install deps: `pip install -r requirements.txt`
- Train SAKT (with item holdout + early stopping + calibration): see block in §4.
- Train HLR baseline: see block in §5.
- Plots: minimal set auto‑saved; use utilities in §7 for aggregates/comparisons.

#### 11) Project structure (active vs legacy)
- Active: `pal/sakt.py`, `pal/train_sakt.py`, `pal/data_sakt.py`, `pal/train_hlr_baseline.py`, plotting utilities in `pal/`.
- Legacy demo (kept, not used in new training): `pal/legacy/` → `policies.py`, `simulator.py`, `cli_demo.py`, `metrics.py`, `state.py`.

#### 12) Common pitfalls and fixes
- Label leakage: always shift correctness/time and mask t=0.
- Overfitting: watch `val_auc`/`val_loss`; use early stopping; prefer smaller `d_model` and higher dropout for small data.
- Calibration drift: apply temperature scaling (already in `train_sakt.py`).
- Synthetic vs real: synthetic sessions are stationary/simple; expect bigger SAKT gains on real logs with richer structure.

This note summarizes the full pipeline I built and how to reason about the core decisions (SAKT vs HLR, which metrics to trust, and how to run the experiments).

