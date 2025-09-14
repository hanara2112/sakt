### pal_rl — RL/Bandit layer for SAKT and Hybrid

This directory adds a lightweight contextual-bandit layer on top of the existing SAKT and Hybrid models to choose the next question adaptively.

What it includes:
- `datasets.py`: loads the question bank and item topics/tags.
- `models.py`: wrappers that load trained checkpoints and output calibrated p(correct).
- `policies.py`: Thompson Sampling and LinUCB over feature vector φ(s,a) = [1, p_hat, topic_score, novelty, time_since_last, I[hard], I[medium]].
- `env.py`: a small student simulator with interests, aptitude, and diversity reward.
- `run_sakt_rl.py` / `run_hybrid_rl.py`: run N episodes and report mean total reward.

Prereqs:
1) Train base models and ensure checkpoints exist in `models/` and `best_temp.txt` files in `runs/...`.

Examples:
```bash
python -m pal_rl.run_sakt_rl --episodes 50 --horizon 40
python -m pal_rl.run_hybrid_rl --episodes 50 --horizon 40
```

Notes:
- The simulator is a stand-in for real logs; plug in your platform’s state and feedback to make it live.
- Add richer features (concept tags, time decay signals, engagement) to φ(s,a) as needed.
- Both scripts currently sample a candidate subset per step for speed; remove this for full search if desired.


