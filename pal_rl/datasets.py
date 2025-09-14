import json
import os
from typing import Dict, List, Tuple

import numpy as np


class QuestionBank:
    def __init__(self, json_path: str) -> None:
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        # Normalize fields
        for x in self.data:
            x['difficulty'] = str(x.get('difficulty', 'easy')).lower()
            x['question'] = x.get('question', '')
        self.items = sorted(self.data, key=lambda x: int(x['id']))
        self.id2idx = {str(x['id']): i for i, x in enumerate(self.items)}
        self.idx2id = {i: str(x['id']) for i, x in enumerate(self.items)}
        diff_map = {'easy': 0, 'medium': 1, 'hard': 2}
        self.difficulties = np.array([diff_map.get(x['difficulty'], 0) for x in self.items], dtype=np.int64)
        self.texts = [x['question'] for x in self.items]
        # Optional tags field: comma-separated topics in input; derive set
        self.topics: List[List[str]] = []
        for x in self.items:
            tags = x.get('tags') or x.get('topic') or ''
            if isinstance(tags, str):
                topics = [t.strip().lower() for t in tags.split(',') if t.strip()]
            elif isinstance(tags, list):
                topics = [str(t).lower() for t in tags]
            else:
                topics = []
            self.topics.append(topics)

    def __len__(self) -> int:
        return len(self.items)

    def difficulty_code(self, idx: int) -> int:
        return int(self.difficulties[idx])

    def topic_overlap(self, idx: int, student_interests: List[str]) -> float:
        if not student_interests:
            return 0.0
        item_topics = set(self.topics[idx])
        if not item_topics:
            return 0.0
        inter = item_topics.intersection(set([t.lower() for t in student_interests]))
        return float(len(inter) / max(1, len(item_topics)))


def load_bank(repo_root: str) -> QuestionBank:
    json_path = os.path.join(repo_root, 'data', '2nd Grade Math Questions.json')
    return QuestionBank(json_path)


