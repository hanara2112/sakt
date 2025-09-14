import math
from typing import Dict, Iterable, List, Sequence, Tuple


MIN_HALF_LIFE_DAYS = 15.0 / (24.0 * 60.0)  # 15 minutes
MAX_HALF_LIFE_DAYS = 274.0                 # ~9 months
LN2 = math.log(2.0)


def pclip(p: float) -> float:
    return min(max(p, 0.0001), 0.9999)


def hclip(h: float) -> float:
    return min(max(h, MIN_HALF_LIFE_DAYS), MAX_HALF_LIFE_DAYS)


class HLRModel:
    """Half-life regression model adapted for PAL.

    This class mirrors the essentials of the Duolingo HLR implementation but is
    simplified for integration. Features are represented as an iterable of
    (feature_key, value) pairs. Weights are a mapping from feature_key to
    weight value.

    Notes on usage with unknown/placeholder data:
    - If no weights are trained, the model still behaves sensibly via the
      fallback feature design: h ≈ base ** (w·x), where w·x starts at 0, so h≈1d.
    - Callers can augment features with domain-specific keys when data is ready
      (e.g., concept, item id, difficulty tags). Those keys will simply be new
      entries in the weight map.
    """

    def __init__(self,
                 lrate: float = 0.001,
                 hlwt: float = 0.01,
                 l2wt: float = 0.1,
                 sigma: float = 1.0,
                 base: float = 2.0,
                 omit_h_term: bool = False,
                 initial_weights: Dict[str, float] = None) -> None:
        self.lrate = lrate
        self.hlwt = hlwt
        self.l2wt = l2wt
        self.sigma = sigma
        self.base = base
        self.omit_h_term = omit_h_term
        self.weights: Dict[str, float] = dict(initial_weights or {})
        self._feature_update_counts: Dict[str, int] = {}

    # ------------------------------- Core math -------------------------------
    def _dot(self, fv: Sequence[Tuple[str, float]]) -> float:
        return sum(self.weights.get(k, 0.0) * v for (k, v) in fv)

    def halflife_days(self, fv: Sequence[Tuple[str, float]]) -> float:
        try:
            dp = self._dot(fv)
            return hclip(self.base ** dp)
        except OverflowError:
            return MAX_HALF_LIFE_DAYS

    def recall_prob(self, t_days: float, fv: Sequence[Tuple[str, float]]) -> float:
        h = self.halflife_days(fv)
        p = 2.0 ** (-t_days / h)
        return pclip(p)

    def predict(self, t_days: float, fv: Sequence[Tuple[str, float]]) -> Tuple[float, float]:
        h = self.halflife_days(fv)
        p = 2.0 ** (-t_days / h)
        return pclip(p), h

    # ----------------------------- Online learning ---------------------------
    def _rate(self, feature_key: str, inst_p: float) -> float:
        count = self._feature_update_counts.get(feature_key, 0)
        return (1.0 / (1.0 + inst_p)) * self.lrate / math.sqrt(1 + count)

    def train_from_observation(self,
                               fv: Sequence[Tuple[str, float]],
                               t_days: float,
                               observed_correct: bool) -> None:
        """Perform one HLR gradient step from a single QA observation.

        Inputs mirror the original HLR training signal structure where:
        - inst.p is the observed recall proportion for this session. With a
          single observation, we approximate it with {0,1} and rely on pclip.
        - inst.h is the target half-life computed from the observed p and delay.
        """
        inst_p = pclip(1.0 if observed_correct else 0.0)
        # For a single observation, define the implicit target half-life that
        # would make p(t) == inst_p under the HLR decay.
        try:
            inst_h = hclip(-t_days / (math.log(inst_p, 2.0)))
        except (ValueError, ZeroDivisionError):
            inst_h = MIN_HALF_LIFE_DAYS

        # Current predictions
        p_hat, h_hat = self.predict(t_days, fv)

        # Gradients (see Settles & Meeder 2016 and repo implementation)
        dlp_dw = 2.0 * (p_hat - inst_p) * (LN2 ** 2) * p_hat * (t_days / h_hat)
        dlh_dw = 2.0 * (h_hat - inst_h) * LN2 * h_hat

        for (k, x_k) in fv:
            rate = self._rate(k, inst_p)
            # Loss on p
            self.weights[k] = self.weights.get(k, 0.0) - rate * dlp_dw * x_k
            # Optional loss on h
            if not self.omit_h_term:
                self.weights[k] -= rate * self.hlwt * dlh_dw * x_k
            # L2 regularization
            self.weights[k] -= rate * self.l2wt * self.weights[k] / (self.sigma ** 2)
            # Count
            self._feature_update_counts[k] = self._feature_update_counts.get(k, 0) + 1

    # ------------------------------ Feature utils ----------------------------
    @staticmethod
    def default_features(right_total: int,
                          wrong_total: int,
                          difficulty_tag: str = None,
                          bias: bool = True) -> List[Tuple[str, float]]:
        """Portable default features compatible with the public HLR design.

        - Uses sqrt(1+right), sqrt(1+wrong) as in the paper.
        - Adds an optional categorical difficulty feature.
        - Always adds a bias term by default.
        """
        fv: List[Tuple[str, float]] = [
            ('right', math.sqrt(1.0 + float(right_total))),
            ('wrong', math.sqrt(1.0 + float(wrong_total))),
        ]
        if bias:
            fv.append(('bias', 1.0))
        if difficulty_tag:
            fv.append((f'difficulty:{difficulty_tag}', 1.0))
        return fv


