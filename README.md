
# PAL — Personal Adaptive Learner (Decision Engine)

Lightweight decision engine for PAL built around a SAKT (Self‑Attentive Knowledge Tracing) state estimator and useful training/evaluation utilities. Includes an HLR baseline and a small set of minimal, high‑signal plots.

## What’s inside

Active modules:

- `pal/sakt.py`: SAKT model
- `pal/data_sakt.py`: dataset utilities + embeddings + item‑holdout splits
- `pal/train_sakt.py`: training with early stopping and temperature calibration
- `pal/train_hlr_baseline.py`: simple probabilistic HLR baseline
- Plotting/analysis: `pal/plot_from_csv.py`, `pal/aggregate_runs.py`, `pal/compare_models.py`, `pal/diagnostics_eval.py`, `pal/scorecard.py`

Legacy (moved to `pal/legacy/`): older HLR bandit demo files `policies.py`, `simulator.py`, `cli_demo.py`, `metrics.py`, `state.py`.

## Quick start (SAKT)

```bash
pip install -r requirements.txt
python -m pal.train_sakt --num_sequences 3000 --seq_len 40 --batch_size 64 --epochs 30 \
  --out_dir runs/sakt_holdout_seed42 --seed 42 --d_model 96 --dropout 0.3 \
  --split_type item --early_metric val_auc --patience 5
```

Minimal plots saved per run:

- `val_auc.png`, `val_acc.png`, `val_ece.png`, `acc_composite.png`, `loss_auc_composite.png`

## HLR baseline

```bash
python -m pal.train_hlr_baseline --num_sequences 3000 --seq_len 50 --batch_size 64 --epochs 20 --out_dir runs/hlr_exp1
```

## Compare runs and scorecard

```bash
python -m pal.compare_models --runA_csv runs/sakt_exp1/training_log.csv --runB_csv runs/hlr_exp1/training_log.csv --out_dir runs/compare_sakt_hlr --nameA SAKT --nameB HLR
python -m pal.scorecard --sakt_csv runs/sakt_exp1/training_log.csv --hlr_csv runs/hlr_exp1/training_log.csv --out runs/scorecard_exp1.png
```

Notes:

- SAKT predicts step t from history up to t−1 and masks t=0 to avoid leakage.
- Temperature scaling is applied on validation logits to improve calibration.
