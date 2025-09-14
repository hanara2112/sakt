from typing import Dict, List

import numpy as np


def build_features(p_hat: float,
                   topic_score: float,
                   time_since_last: float,
                   difficulty_code: int,
                   novelty: float) -> np.ndarray:
    """Feature vector φ(s,a) for bandit policies.

    [1, p_hat, topic_score, novelty, time_since_last, I[hard], I[medium]]
    """
    is_hard = 1.0 if difficulty_code == 2 else 0.0
    is_medium = 1.0 if difficulty_code == 1 else 0.0
    x = np.array([
        1.0,
        float(p_hat),
        float(topic_score),
        float(novelty),
        float(time_since_last),
        is_hard,
        is_medium,
    ], dtype=float)
    return x


