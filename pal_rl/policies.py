import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Action:
    item_idx: int


class Policy:
    def select_action(self, features: List[np.ndarray]) -> Tuple[Action, Dict]:
        raise NotImplementedError

    def update(self, action: Action, reward: float, info: Dict) -> None:
        pass


class ThompsonLinearPolicy(Policy):
    """Bayesian linear Thompson Sampling over contextual features.

    x in R^d includes: [1, p_hat, topic_score, novelty, time_since_last, I[hard], I[medium]]
    """

    def __init__(self, d: int, lambda_prior: float = 1.0, v: float = 0.5) -> None:
        self.d = d
        self.lambda_prior = float(lambda_prior)
        self.v = float(v)
        self.A = np.eye(self.d, dtype=float) * self.lambda_prior
        self.b = np.zeros((self.d, 1), dtype=float)

    def select_action(self, features: List[np.ndarray]) -> Tuple[Action, Dict]:
        A_inv = np.linalg.inv(self.A)
        mean = A_inv.dot(self.b)
        cov = (self.v ** 2) * A_inv
        try:
            theta_tilde = np.random.multivariate_normal(mean.reshape(-1), cov).reshape(self.d, 1)
        except np.linalg.LinAlgError:
            diag = np.clip(np.diag(cov), 1e-12, None)
            theta_tilde = (mean.reshape(-1) + np.random.normal(0.0, np.sqrt(diag))).reshape(self.d, 1)

        best_idx = 0
        best_score = -1e18
        for i, x in enumerate(features):
            score = float(x.reshape(1, -1).dot(theta_tilde)[0, 0])
            if score > best_score:
                best_score = score
                best_idx = i
        return Action(best_idx), {'theta': theta_tilde}

    def update(self, action: Action, reward: float, info: Dict) -> None:
        x = info.get('x')
        if x is None:
            return
        x = x.reshape(self.d, 1)
        self.A += x.dot(x.T)
        self.b += x * float(reward)


class LinUCBPolicy(Policy):
    def __init__(self, d: int, alpha: float = 1.0) -> None:
        self.d = d
        self.alpha = float(alpha)
        self.A = np.eye(self.d, dtype=float)
        self.b = np.zeros((self.d, 1), dtype=float)

    def select_action(self, features: List[np.ndarray]) -> Tuple[Action, Dict]:
        A_inv = np.linalg.inv(self.A)
        theta = A_inv.dot(self.b)
        best_idx = 0
        best_ucb = -1e18
        for i, x in enumerate(features):
            x = x.reshape(self.d, 1)
            mean = float(x.T.dot(theta))
            var = float(x.T.dot(A_inv).dot(x))
            ucb = mean + self.alpha * math.sqrt(max(var, 1e-12))
            if ucb > best_ucb:
                best_ucb = ucb
                best_idx = i
        return Action(best_idx), {}

    def update(self, action: Action, reward: float, info: Dict) -> None:
        x = info.get('x')
        if x is None:
            return
        x = x.reshape(self.d, 1)
        self.A += x.dot(x.T)
        self.b += x * float(reward)


