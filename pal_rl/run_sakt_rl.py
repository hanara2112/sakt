import argparse
import os
from typing import List

import numpy as np
import torch
import matplotlib.pyplot as plt
import csv

from pal_rl.datasets import load_bank
from pal_rl.models import SAKTPredictor
from pal_rl.policies import ThompsonLinearPolicy
from pal_rl.features import build_features
from pal_rl.env import StudentEnv, StudentProfile

from pal.data_sakt import SAKTDataset
from pal.embeddings import TextEmbeddingService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo_root', default=os.path.dirname(os.path.dirname(__file__)))
    ap.add_argument('--checkpoint', default='models/sakt.pt')
    ap.add_argument('--best_temp', default='runs/sakt_exp1/best_temp.txt')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--horizon', type=int, default=40)
    ap.add_argument('--policy', default='ts', choices=['ts', 'linucb'])
    ap.add_argument('--out_dir', default='runs/rl_sakt')
    args = ap.parse_args()

    bank = load_bank(args.repo_root)
    predictor = SAKTPredictor(num_items=len(bank), checkpoint_path=os.path.join(args.repo_root, args.checkpoint))
    # Load temperature if available
    try:
        with open(os.path.join(args.repo_root, args.best_temp), 'r') as f:
            predictor.set_temperature(float(f.read().strip()))
    except Exception:
        pass

    # Build a dummy dataset object to format single-step batches
    emb_service = TextEmbeddingService()
    text_embeds = torch.tensor(emb_service.encode_texts([str(x['id']) for x in bank.items], bank.texts), dtype=torch.float32)

    d = 7
    if args.policy == 'ts':
        policy = ThompsonLinearPolicy(d=d)
    else:
        from pal_rl.policies import LinUCBPolicy
        policy = LinUCBPolicy(d=d, alpha=1.0)

    rng = np.random.RandomState(42)
    rewards: List[float] = []
    for ep in range(args.episodes):
        profile = StudentProfile(interests=['harry potter', 'magic'] if ep % 2 == 0 else ['dinosaurs'], aptitude=float(rng.uniform(0.4, 0.8)))
        env = StudentEnv(num_items=len(bank), difficulty_codes=bank.difficulties, topics=bank.topics, profile=profile)
        # Minimal history tensors (one sequence) grow over time
        item_ids = torch.zeros((1, args.horizon), dtype=torch.long)
        difficulties = torch.zeros((1, args.horizon), dtype=torch.long)
        correctness = torch.zeros((1, args.horizon), dtype=torch.float32)
        time_gaps = torch.zeros((1, args.horizon), dtype=torch.long)
        text_batch = text_embeds[item_ids]

        ep_reward = 0.0
        for t in range(args.horizon):
            # Score each candidate item (sample subset for speed)
            candidates = rng.choice(len(bank), size=min(50, len(bank)), replace=False)
            feats = []
            for idx in candidates:
                # Build one-step batch with current history prefix
                item_ids[0, t] = int(idx)
                difficulties[0, t] = int(bank.difficulty_code(int(idx)))
                text_batch = text_embeds[item_ids]
                batch = {
                    'item_ids': item_ids[:, :t+1],
                    'difficulties': difficulties[:, :t+1],
                    'correctness': correctness[:, :t+1],
                    'time_gaps': time_gaps[:, :t+1],
                    'text_embeds': text_batch[:, :t+1],
                }
                p = float(predictor.predict_probs(batch)[0, t].cpu().numpy())
                topic_score = env.topic_overlap(int(idx))
                last_seen = env.last_seen[int(idx)]
                tsl = 0.0 if last_seen < 0 else float((env.timestep - last_seen) / 10.0)
                novelty = 1.0 if last_seen < 0 else max(0.0, 1.0 - (env.recent_items.count(int(idx)) / 5.0))
                feats.append(build_features(p, topic_score, tsl, bank.difficulty_code(int(idx)), novelty))
            act, _ = policy.select_action(feats)
            chosen_idx = int(candidates[act.item_idx])
            chosen_x = feats[act.item_idx]

            # Execute in env
            item_ids[0, t] = chosen_idx
            difficulties[0, t] = int(bank.difficulty_code(chosen_idx))
            text_batch = text_embeds[item_ids]
            batch = {
                'item_ids': item_ids[:, :t+1],
                'difficulties': difficulties[:, :t+1],
                'correctness': correctness[:, :t+1],
                'time_gaps': time_gaps[:, :t+1],
                'text_embeds': text_batch[:, :t+1],
            }
            p_hat = float(predictor.predict_probs(batch)[0, t].cpu().numpy())
            y, info = env.step(chosen_idx, p_hat, topic_score=env.topic_overlap(chosen_idx))
            correctness[0, t] = float(y)
            r = float(info['reward'])
            ep_reward += r
            policy.update(act, r, {'x': chosen_x})
        rewards.append(ep_reward)
        print(f'Episode {ep+1}/{args.episodes}: total_reward={ep_reward:.3f}')

    print('Mean total reward:', float(np.mean(rewards)))

    # Save results
    out_dir = os.path.join(args.repo_root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'episode_rewards.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode', 'total_reward'])
        for i, r in enumerate(rewards, start=1):
            w.writerow([i, float(r)])
    xs = list(range(1, len(rewards) + 1))
    plt.figure(figsize=(7, 4))
    plt.plot(xs, rewards, marker='o')
    plt.xlabel('episode'); plt.ylabel('total_reward'); plt.title('RL — SAKT Thompson Sampling')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'episode_reward.png')); plt.close()


if __name__ == '__main__':
    main()


