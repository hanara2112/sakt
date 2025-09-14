from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class StudentProfile:
    interests: List[str]
    aptitude: float  # baseline skill in [0,1]
    boredom_rate: float = 0.01  # penalize repetition


class StudentEnv:
    """Minimal simulator for offline RL experiments.

    - Maintains per-item counts and last seen time.
    - Generates correctness based on model p_hat plus latent aptitude and topic interest bonus.
    - Returns reward that combines challenge-zone, interest, spacing, and diversity.
    """

    def __init__(self, num_items: int, difficulty_codes: np.ndarray, topics: List[List[str]], profile: StudentProfile) -> None:
        self.num_items = num_items
        self.difficulty_codes = difficulty_codes
        self.topics = topics
        self.profile = profile
        self.timestep = 0
        self.right = np.zeros(num_items, dtype=int)
        self.wrong = np.zeros(num_items, dtype=int)
        self.last_seen = -np.ones(num_items, dtype=int)
        self.recent_items: List[int] = []

    def topic_overlap(self, idx: int) -> float:
        if not self.profile.interests:
            return 0.0
        s = set([t.lower() for t in self.profile.interests])
        it = set([t.lower() for t in self.topics[idx]])
        if not it:
            return 0.0
        return float(len(s.intersection(it)) / max(1, len(it)))

    def step(self, item_idx: int, p_hat: float, topic_score: float = None) -> Tuple[int, Dict]:
        # Adjust predicted probability with aptitude and interest
        interest = self.topic_overlap(item_idx) if topic_score is None else float(topic_score)
        diff = int(self.difficulty_codes[item_idx])
        # Harder items reduce effective p; easier increase slightly
        diff_adj = {0: +0.03, 1: -0.02, 2: -0.06}[diff]
        p_eff = np.clip(p_hat + 0.15 * (self.profile.aptitude - 0.5) + 0.10 * interest + diff_adj, 0.01, 0.99)

        # Sample correctness
        y = 1 if np.random.rand() < p_eff else 0

        # Update counters
        self.timestep += 1
        self.last_seen[item_idx] = self.timestep
        if y:
            self.right[item_idx] += 1
        else:
            self.wrong[item_idx] += 1
        self.recent_items.append(item_idx)
        if len(self.recent_items) > 10:
            self.recent_items.pop(0)

        # Reward components
        chal = 1.0 - abs(p_hat - 0.7)                # challenge-zone around 0.7
        interest_bonus = interest                     # encourage preferred topics
        diversity = 1.0 - (self.recent_items.count(item_idx) / 10.0)  # discourage repetition
        reward = 0.6 * chal + 0.25 * interest_bonus + 0.15 * diversity
        return y, {
            'p_eff': p_eff,
            'interest': interest,
            'diversity': diversity,
            'reward': reward,
        }


