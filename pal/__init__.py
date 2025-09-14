"""PAL package (modern training pipeline).

Modules kept active:
- sakt: SAKT model
- data_sakt: dataset and embeddings utilities
- train_sakt: training with early stopping + calibration
- train_hlr_baseline: HLR baseline trainer
- plotting utilities: plot_from_csv, aggregate_runs, compare_models, diagnostics_eval, scorecard

Legacy demo modules moved to pal/legacy/ (policies, simulator, cli_demo, metrics, state).
"""

__all__ = [
    'sakt',
    'data_sakt',
    'train_sakt',
    'train_hlr_baseline',
    'plot_from_csv',
    'aggregate_runs',
    'compare_models',
    'diagnostics_eval',
    'scorecard',
]


