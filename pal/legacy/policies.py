import math
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .hlr import HLRModel
from .state import LearnerState, ItemState


@dataclass
class Action:
    item_id: str


class Policy:
    def select_action(self, state: LearnerState, model: HLRModel) -> Tuple[Action, Dict]:
        raise NotImplementedError

    def update(self, action: Action, reward: float, info: Dict) -> None:
        pass


class GreedyHLRPolicy(Policy):
    """Chooses the item closest to target recall probability (challenge zone).

    Score = -(abs(p_est - target_p)) + due_bonus_coef * (t_days / h_est)
    """

    def __init__(self, target_p: float = 0.6, due_bonus_coef: float = 0.1) -> None:
        self.target_p = target_p
        self.due_bonus_coef = due_bonus_coef

    def _score_item(self, item: ItemState, state: LearnerState, model: HLRModel) -> Tuple[float, Dict]:
        t_days = item.time_since_last_days(state.now_ts)
        fv = HLRModel.default_features(item.right_total, item.wrong_total, item.difficulty)
        p_est, h_est = model.predict(t_days, fv)
        challenge = -abs(p_est - self.target_p)
        due = t_days / max(1e-6, h_est)
        score = challenge + self.due_bonus_coef * due
        return score, {
            't_days': t_days,
            'p_est': p_est,
            'h_est': h_est,
            'fv': fv,
        }

    def select_action(self, state: LearnerState, model: HLRModel) -> Tuple[Action, Dict]:
        best_score = -1e18
        best_item: Optional[ItemState] = None
        best_info: Dict = {}
        items = state.get_items()
        random.shuffle(items)  # break ties stochastically
        for item in items:
            score, info = self._score_item(item, state, model)
            if score > best_score:
                best_score = score
                best_item = item
                best_info = info
        assert best_item is not None
        return Action(best_item.item_id), best_info


class LinUCBPolicy(Policy):
    """Global linear UCB over compact features derived from HLR estimates.

    Feature vector φ(s,a) = [1, p_est, log(1+h_est), t_days, I[hard], I[medium]]
    (easy is baseline; any unseen difficulty falls back to zeros)
    """

    def __init__(self, alpha: float = 1.0, feature_dim: int = 6) -> None:
        self.alpha = alpha
        self.d = feature_dim
        self.A = np.eye(self.d, dtype=float)
        self.b = np.zeros((self.d, 1), dtype=float)
        self._last_x: Dict[str, np.ndarray] = {}

    def _phi(self, item: ItemState, state: LearnerState, model: HLRModel) -> Tuple[np.ndarray, Dict]:
        t_days = item.time_since_last_days(state.now_ts)
        fv = HLRModel.default_features(item.right_total, item.wrong_total, item.difficulty)
        p_est, h_est = model.predict(t_days, fv)
        is_hard = 1.0 if item.difficulty.lower() == 'hard' else 0.0
        is_medium = 1.0 if item.difficulty.lower() == 'medium' else 0.0
        phi = np.array([
            1.0,
            p_est,
            math.log(1.0 + h_est),
            t_days,
            is_hard,
            is_medium,
        ], dtype=float).reshape(self.d, 1)
        return phi, {
            't_days': t_days,
            'p_est': p_est,
            'h_est': h_est,
            'fv': fv,
        }

    def select_action(self, state: LearnerState, model: HLRModel) -> Tuple[Action, Dict]:
        A_inv = np.linalg.inv(self.A)
        theta = A_inv.dot(self.b)
        best_score = -1e18
        best_item: Optional[ItemState] = None
        best_info: Dict = {}
        for item in state.get_items():
            x, info = self._phi(item, state, model)
            mean = float(x.T.dot(theta))
            var = float(x.T.dot(A_inv).dot(x))
            ucb = mean + self.alpha * math.sqrt(max(var, 1e-12))
            if ucb > best_score:
                best_score = ucb
                best_item = item
                best_info = info
                best_info['x'] = x
        assert best_item is not None
        act = Action(best_item.item_id)
        self._last_x[act.item_id] = best_info['x']
        return act, best_info

    def update(self, action: Action, reward: float, info: Dict) -> None:
        x = info.get('x') or self._last_x.get(action.item_id)
        if x is None:
            return
        self.A += x.dot(x.T)
        self.b += x * float(reward)



class ThompsonLinearPolicy(Policy):
    """Bayesian Linear Thompson Sampling over HLR-derived contextual features.

    We maintain a Gaussian posterior over the linear reward model:
        r = x^T theta + noise,  theta ~ N(0, lambda^{-1} I)

    Posterior precision A = lambda I + sum x x^T,  mean = A^{-1} b with b = sum x r.
    At selection time, we sample theta_tilde ~ N(mean, v^2 A^{-1}) and pick argmax x^T theta_tilde.

    Feature vector φ(s,a) = [1, p_est, log(1+h_est), t_days, I[hard], I[medium]]
    """

    def __init__(self,
                 lambda_prior: float = 1.0,
                 v: float = 0.5,
                 feature_dim: int = 6) -> None:
        self.lambda_prior = lambda_prior
        self.v = v
        self.d = feature_dim
        self.A = np.eye(self.d, dtype=float) * float(self.lambda_prior)
        self.b = np.zeros((self.d, 1), dtype=float)
        self._last_x: Dict[str, np.ndarray] = {}

    def _phi(self, item: ItemState, state: LearnerState, model: HLRModel) -> Tuple[np.ndarray, Dict]:
        t_days = item.time_since_last_days(state.now_ts)
        fv = HLRModel.default_features(item.right_total, item.wrong_total, item.difficulty)
        p_est, h_est = model.predict(t_days, fv)
        is_hard = 1.0 if item.difficulty.lower() == 'hard' else 0.0
        is_medium = 1.0 if item.difficulty.lower() == 'medium' else 0.0
        phi = np.array([
            1.0,
            p_est,
            math.log(1.0 + h_est),
            t_days,
            is_hard,
            is_medium,
        ], dtype=float).reshape(self.d, 1)
        return phi, {
            't_days': t_days,
            'p_est': p_est,
            'h_est': h_est,
            'fv': fv,
        }

    def select_action(self, state: LearnerState, model: HLRModel) -> Tuple[Action, Dict]:
        A_inv = np.linalg.inv(self.A)
        mean = A_inv.dot(self.b)  # d x 1
        # Draw theta_tilde ~ N(mean, v^2 A^{-1})
        cov = (self.v ** 2) * A_inv
        try:
            theta_tilde = np.random.multivariate_normal(mean.reshape(-1), cov).reshape(self.d, 1)
        except np.linalg.LinAlgError:
            # Fallback to diagonal-only in case of numerical issues
            diag = np.clip(np.diag(cov), 1e-12, None)
            theta_tilde = (mean.reshape(-1) + np.random.normal(0.0, np.sqrt(diag))).reshape(self.d, 1)

        best_score = -1e18
        best_item: Optional[ItemState] = None
        best_info: Dict = {}
        for item in state.get_items():
            x, info = self._phi(item, state, model)
            score = float(x.T.dot(theta_tilde))
            if score > best_score:
                best_score = score
                best_item = item
                best_info = info
                best_info['x'] = x
        assert best_item is not None
        act = Action(best_item.item_id)
        self._last_x[act.item_id] = best_info['x']
        return act, best_info

    def update(self, action: Action, reward: float, info: Dict) -> None:
        x = info.get('x') or self._last_x.get(action.item_id)
        if x is None:
            return
        self.A += x.dot(x.T)
        self.b += x * float(reward)


