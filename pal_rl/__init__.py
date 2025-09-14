"""RL extensions for PAL models (SAKT and Hybrid).

Modules:
- datasets: load question bank, topic tagging helpers
- models: SAKT/Hybrid predictors wrapping trained checkpoints
- policies: Thompson Sampling / LinUCB over contextual features
- env: simple student simulator with interests and difficulty dynamics
- run_sakt_rl.py / run_hybrid_rl.py: experiment entry points
"""


