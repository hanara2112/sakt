import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


SECONDS_PER_DAY = 24.0 * 60.0 * 60.0


@dataclass
class ItemState:
    """Tracks learner–item interaction state.

    If used with the simulator, `true_half_life_days` represents the ground
    truth memory parameter used to sample outcomes. In production, this can be
    omitted and only estimated by the model.
    """

    item_id: str
    concept_id: str
    difficulty: str
    right_total: int = 0
    wrong_total: int = 0
    last_seen_ts: Optional[float] = None  # UNIX seconds
    true_half_life_days: Optional[float] = None  # simulator-only

    def record_result(self, correct: bool, now_ts: float) -> None:
        if correct:
            self.right_total += 1
        else:
            self.wrong_total += 1
        self.last_seen_ts = now_ts

    def time_since_last_days(self, now_ts: float) -> float:
        if self.last_seen_ts is None:
            return 1e9  # unseen items are "very due"
        return max(0.0, (now_ts - self.last_seen_ts) / SECONDS_PER_DAY)


@dataclass
class LearnerState:
    """Holds the per-learner, per-item states and session context."""

    items: Dict[str, ItemState] = field(default_factory=dict)
    now_ts: float = field(default_factory=lambda: time.time())

    def get_items(self) -> List[ItemState]:
        return list(self.items.values())

    def get_item(self, item_id: str) -> ItemState:
        return self.items[item_id]

    def add_item(self, item: ItemState) -> None:
        self.items[item.item_id] = item

    def advance_time(self, seconds: float) -> None:
        self.now_ts += seconds


