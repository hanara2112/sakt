from typing import Dict, List


def mean(xs: List[float]) -> float:
    return sum(xs) / max(1, len(xs))


def summarize_trajectory(rewards: List[float], corrects: List[bool]) -> Dict:
    return {
        'steps': len(rewards),
        'return': sum(rewards),
        'avg_reward': mean(rewards) if rewards else 0.0,
        'accuracy': mean([1.0 if c else 0.0 for c in corrects]) if corrects else 0.0,
    }


