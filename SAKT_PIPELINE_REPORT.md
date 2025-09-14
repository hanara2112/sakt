### Personal Adaptive Learner — SAKT Pipeline Report

#### Objective
Build a personal adaptive learner that estimates a learner’s mastery from interaction sequences and selects appropriate question difficulty. We model next-step correctness with SAKT (Self‑Attentive Knowledge Tracing), compare against a probabilistic HLR baseline, and evaluate with ranking and calibration metrics.

---

#### Data and features
- Dataset: `data/2nd Grade Math Questions.json` with fields {id, question text, options, answer, difficulty ∈ {easy, medium, hard}}.
- Text features: MiniLM sentence embeddings (384‑d) via `sentence-transformers/all-MiniLM-L6-v2`, cached at `data/emb_cache_minilm.json`.
- Per-step inputs to the model:
  - item_id (question), difficulty code (0/1/2)
  - previous‑step correctness (shifted to prevent leakage)
  - time gap before step (binned)
  - text embedding of the current question (projected to model dim)

---

#### Model: SAKT (Self‑Attentive Knowledge Tracing)
- Implementation: `pal/sakt.py`
- Architecture:
  - Embeddings: item, difficulty, previous correctness, time, projected text embedding
  - One causal self‑attention block (MultiheadAttention) + FFN + LayerNorm
  - Output: per‑step probability of correctness
- Leakage fix: predict at time t using only history up to t−1 (mask t=0 in loss/metrics).
- Optional: return logits for calibration (temperature scaling).

---

#### Training and calibration
- Script: `pal/train_sakt.py`
- Key options:
  - `--d_model` (e.g., 96) and `--dropout` (e.g., 0.3)
  - `--split_type sequence|item` for standard vs item‑holdout evaluation
  - `--early_metric val_auc|val_loss` + `--patience` for early stopping
  - `--seed`, `--epochs`, `--batch_size`, `--num_sequences`, `--seq_len`
- Optimization: Adam, BCE loss with masking, gradient clip 1.0
- Calibration: temperature scaling on validation logits each epoch; best checkpoint reloaded.

Run example (item holdout, smaller SAKT, early stopping + calibration):
```bash
python -m pal.train_sakt \
  --num_sequences 3000 --seq_len 40 --batch_size 64 --epochs 30 \
  --out_dir runs/sakt_holdout_seed42 --seed 42 \
  --d_model 96 --dropout 0.3 --split_type item \
  --early_metric val_auc --patience 5
```

---

#### Baseline: Half‑Life Regression (HLR)
- Implementation: `pal/hlr.py` and `pal/train_hlr_baseline.py`
- Predicts recall probability from simple features (right/wrong counts, difficulty, spacing) with online updates.

Run example:
```bash
python -m pal.train_hlr_baseline \
  --num_sequences 3000 --seq_len 50 --batch_size 64 --epochs 20 \
  --out_dir runs/hlr_exp1
```

---

#### Evaluation metrics and plots
- Metrics (validation; higher is better unless noted):
  - AUC (ranking), Accuracy (thresholded), Brier (↓), ECE (calibration, ↓), per‑difficulty accuracies
- Plot utilities:
  - From training logs: `pal/plot_from_csv.py` (composites, heatmaps)
  - Aggregate across seeds: `pal/aggregate_runs.py` (mean±std curves)
  - Compare runs: `pal/compare_models.py` (SAKT vs HLR overlays)
  - Diagnostics: `pal/diagnostics_eval.py` (confusion matrix, reliability diagram, probability histogram)
  - One‑page scorecard: `pal/scorecard.py` (best‑epoch AUC, Acc, ECE)

Examples:
```bash
# Composites + heatmaps
python -m pal.plot_from_csv --csv runs/sakt_holdout_seed42/training_log.csv

# Aggregate mean±std over seeds
python -m pal.aggregate_runs --csvs \
  runs/sakt_holdout_seed42/training_log.csv \
  runs/sakt_holdout_seed43/training_log.csv \
  runs/sakt_holdout_seed44/training_log.csv \
  --out_dir runs/sakt_holdout_agg --label SAKT_holdout

# Compare SAKT vs HLR
python -m pal.compare_models \
  --runA_csv runs/sakt_exp1/training_log.csv \
  --runB_csv runs/hlr_exp1/training_log.csv \
  --out_dir runs/compare_sakt_hlr --nameA SAKT --nameB HLR

# Scorecard (best‑epoch)
python -m pal.scorecard \
  --sakt_csv runs/sakt_exp1/training_log.csv \
  --hlr_csv runs/hlr_exp1/training_log.csv \
  --out runs/scorecard_exp1.png
```

---

#### Key findings (from your runs)
- On synthetic data, SAKT vs HLR accuracy is similar, but SAKT’s AUC is consistently higher (~0.57 vs ~0.50), meaning better ranking for adaptive selection.
- With early stopping and temperature scaling, SAKT shows good calibration (low ECE) under item‑holdout; HLR probabilities are poorly calibrated.
- Per‑difficulty accuracy follows expected order (easy > medium > hard).

Interpretation:
- For a personal adaptive learner, ranking and calibration matter more than raw accuracy: they drive which difficulty to present next and how confident we are. SAKT is the better choice here; HLR is a good sanity baseline.

---

#### Next steps
- Policy integration: Thompson Sampling over SAKT state to choose difficulty within a target success band.
- Real data: replace synthetic generator with actual interaction logs; add concept tags, response time, and item metadata.
- Regularization and ablations: tune `d_model`, dropout, and history length; run multiple seeds and report mean±std.

---

#### File map (added/updated)
- `pal/sakt.py` — SAKT model
- `pal/train_sakt.py` — training with early stopping + calibration
- `pal/data_sakt.py` — dataset, embeddings, item‑holdout split
- `pal/plot_from_csv.py`, `pal/aggregate_runs.py`, `pal/compare_models.py`, `pal/diagnostics_eval.py`, `pal/scorecard.py` — evaluations and plots
- `pal/train_hlr_baseline.py` — HLR baseline

This report summarizes the pipeline so you can present SAKT’s approach, how to run it, and why it’s preferred for adaptive decision making.
