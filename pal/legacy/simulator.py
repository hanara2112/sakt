import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .hlr import HLRModel, pclip
from .state import LearnerState, ItemState, SECONDS_PER_DAY


@dataclass
class StepResult:
    correct: bool
    reward: float
    info: Dict


class HLRSimulator:
    """Simple environment that uses item.true_half_life_days to sample answers.

    This lets us pretrain or compare policies offline without real users.
    """

    def __init__(self,
                 learner: LearnerState,
                 model: HLRModel,
                 correct_reward: float = 1.0,
                 challenge_bonus_lambda: float = 0.5,
                 spacing_bonus_lambda: float = 0.2,
                 frustration_penalty: float = 0.5,
                 target_p_low: float = 0.3,
                 target_p_high: float = 0.7) -> None:
        self.learner = learner
        self.model = model
        self.correct_reward = correct_reward
        self.challenge_bonus_lambda = challenge_bonus_lambda
        self.spacing_bonus_lambda = spacing_bonus_lambda
        self.frustration_penalty = frustration_penalty
        self.target_p_low = target_p_low
        self.target_p_high = target_p_high
        self._consec_wrong: Dict[str, int] = {}

    def _sample_correct(self, item: ItemState) -> Tuple[bool, Dict]:
        # Sample from the simulator's ground-truth half-life if available,
        # otherwise fall back to the model's estimate.
        t_days = item.time_since_last_days(self.learner.now_ts)
        if item.true_half_life_days is not None:
            p = pclip(2.0 ** (-t_days / item.true_half_life_days))
            h = item.true_half_life_days
            fv = None
        else:
            fv = HLRModel.default_features(item.right_total, item.wrong_total, item.difficulty)
            p, h = self.model.predict(t_days, fv)
        correct = random.random() < p
        return correct, {'t_days': t_days, 'p_used': p, 'h_used': h, 'fv': fv}

    def _reward(self, item: ItemState, p_used: float, info: Dict, correct: bool) -> float:
        reward = self.correct_reward * (1.0 if correct else 0.0)
        # challenge zone bonus
        if self.target_p_low <= p_used <= self.target_p_high:
            reward += self.challenge_bonus_lambda
        # spacing bonus: larger t/h is better
        t = info['t_days']
        h = info['h_used']
        reward += self.spacing_bonus_lambda * (t / max(h, 1e-6))
        # frustration penalty on streaks
        streak = self._consec_wrong.get(item.item_id, 0)
        if streak >= 2:
            reward -= self.frustration_penalty
        return reward

    def step(self, item_id: str, advance_seconds: float = 30.0) -> StepResult:
        item = self.learner.get_item(item_id)
        correct, sample_info = self._sample_correct(item)
        reward = self._reward(item, sample_info['p_used'], sample_info, correct)

        # Update learner state and (optionally) model
        self.learner.get_item(item_id).record_result(correct, self.learner.now_ts)
        if sample_info.get('fv') is not None:
            t_days = sample_info['t_days']
            self.model.train_from_observation(sample_info['fv'], t_days, correct)

        # Track streaks
        if correct:
            self._consec_wrong[item_id] = 0
        else:
            self._consec_wrong[item_id] = self._consec_wrong.get(item_id, 0) + 1

        # Advance simulated time
        self.learner.advance_time(advance_seconds)

        return StepResult(correct=correct, reward=reward, info=sample_info)

    @staticmethod
    def make_demo_learner(num_items: int = 20) -> LearnerState:
        learner = LearnerState()
        # Create synthetic items with a range of true half-lives
        for i in range(num_items):
            difficulty = 'easy' if i % 3 == 0 else ('medium' if i % 3 == 1 else 'hard')
            # true half-life from ~0.2 to ~30 days
            true_h = 0.2 * (1.5 ** (i % 10))
            item = ItemState(
                item_id=f'item_{i}',
                concept_id=f'concept_{i%5}',
                difficulty=difficulty,
                true_half_life_days=true_h,
            )
            learner.add_item(item)
        return learner


