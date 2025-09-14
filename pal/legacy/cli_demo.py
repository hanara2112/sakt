import argparse
from typing import List

from .hlr import HLRModel
from .metrics import summarize_trajectory
from .policies import GreedyHLRPolicy, LinUCBPolicy, ThompsonLinearPolicy
from .simulator import HLRSimulator


def run_demo(policy_name: str, steps: int) -> None:
    model = HLRModel()
    learner = HLRSimulator.make_demo_learner()

    if policy_name == 'greedy':
        policy = GreedyHLRPolicy()
    elif policy_name == 'linucb':
        policy = LinUCBPolicy()
    elif policy_name == 'thompson':
        policy = ThompsonLinearPolicy()
    else:
        raise ValueError('Unknown policy: %s' % policy_name)

    sim = HLRSimulator(learner, model)

    rewards: List[float] = []
    corrects: List[bool] = []
    for _ in range(steps):
        action, info = policy.select_action(learner, model)
        step = sim.step(action.item_id)
        policy.update(action, step.reward, info)
        rewards.append(step.reward)
        corrects.append(step.correct)

    summary = summarize_trajectory(rewards, corrects)
    print('Demo summary:', summary)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Run PAL decision engine demo.')
    ap.add_argument('--policy', default='greedy', choices=['greedy', 'linucb', 'thompson'])
    ap.add_argument('--steps', type=int, default=100)
    args = ap.parse_args()
    run_demo(args.policy, args.steps)


