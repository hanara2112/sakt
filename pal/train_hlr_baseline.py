import os
import argparse
import math
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import csv

from .hlr import HLRModel, pclip
from .data_sakt import create_dataloaders

SECONDS_PER_DAY = 24.0 * 60.0 * 60.0
MIN_PER_DAY = 60.0 * 24.0


def bce_loss(p: float, y: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def brier_score(ps: List[float], ys: List[int]) -> float:
    arr_p = np.array(ps, dtype=float)
    arr_y = np.array(ys, dtype=float)
    return float(np.mean((arr_p - arr_y) ** 2)) if len(ps) else float('nan')


def auc_score(ps: List[float], ys: List[int]) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        if len(set(ys)) < 2:
            return float('nan')
        return float(roc_auc_score(ys, ps))
    except Exception:
        return float('nan')


def ece_score(ps: List[float], ys: List[int], n_bins: int = 10) -> float:
    if not ps:
        return float('nan')
    p = np.array(ps)
    y = np.array(ys)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i < n_bins - 1:
            sel = (p >= lo) & (p < hi)
        else:
            sel = (p >= lo) & (p <= hi)
        if sel.sum() == 0:
            continue
        conf = float(p[sel].mean())
        acc = float(((p[sel] > 0.5).astype(float) == y[sel]).mean())
        ece += (sel.mean() * abs(conf - acc))
    return float(ece)


def evaluate(model: HLRModel, loader, difficulty_map: Dict[int, str]) -> Tuple[float, float, Dict[str, float]]:
    all_ps: List[float] = []
    all_ys: List[int] = []
    all_diffs: List[int] = []
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        item_ids = batch['item_ids'].numpy()  # [B, T]
        diffs = batch['difficulties'].numpy()
        correctness = batch['correctness'].numpy()
        gaps = batch['time_gaps'].numpy()
        B, T = item_ids.shape
        for b in range(B):
            last_seen_min: Dict[int, float] = {}
            right_counts: Dict[int, int] = {}
            wrong_counts: Dict[int, int] = {}
            time_min = 0.0
            for t in range(T):
                idx = int(item_ids[b, t])
                diff_code = int(diffs[b, t])
                y = float(correctness[b, t])
                gap_min = float(gaps[b, t])
                time_min += gap_min
                if idx in last_seen_min:
                    t_days = max(0.0, (time_min - last_seen_min[idx]) / MIN_PER_DAY)
                else:
                    t_days = 0.0
                r = right_counts.get(idx, 0)
                w = wrong_counts.get(idx, 0)
                fv = HLRModel.default_features(r, w, difficulty_map.get(diff_code, None))
                p_hat, _ = model.predict(t_days, fv)
                if t > 0:
                    total_loss += bce_loss(p_hat, y)
                    total_count += 1
                    all_ps.append(p_hat)
                    all_ys.append(int(y))
                    all_diffs.append(diff_code)
                # do not update during pure evaluation
                last_seen_min[idx] = time_min
                if y >= 0.5:
                    right_counts[idx] = r + 1
                else:
                    wrong_counts[idx] = w + 1

    avg_loss = total_loss / max(1, total_count)
    acc = float(np.mean((np.array(all_ps) > 0.5) == np.array(all_ys))) if all_ps else float('nan')
    metrics: Dict[str, float] = {}
    metrics['brier'] = brier_score(all_ps, all_ys)
    metrics['auc'] = auc_score(all_ps, all_ys)
    metrics['ece'] = ece_score(all_ps, all_ys)
    for name, code in [('easy', 0), ('medium', 1), ('hard', 2)]:
        sel = [i for i, d in enumerate(all_diffs) if d == code]
        if sel:
            acc_d = float(np.mean((np.array(all_ps)[sel] > 0.5) == np.array(all_ys)[sel]))
            metrics[f'acc_{name}'] = acc_d
    return avg_loss, acc, metrics


def train_epoch(model: HLRModel, loader, difficulty_map: Dict[int, str]) -> float:
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        item_ids = batch['item_ids'].numpy()
        diffs = batch['difficulties'].numpy()
        correctness = batch['correctness'].numpy()
        gaps = batch['time_gaps'].numpy()
        B, T = item_ids.shape
        for b in range(B):
            last_seen_min: Dict[int, float] = {}
            right_counts: Dict[int, int] = {}
            wrong_counts: Dict[int, int] = {}
            time_min = 0.0
            for t in range(T):
                idx = int(item_ids[b, t])
                diff_code = int(diffs[b, t])
                y = float(correctness[b, t])
                gap_min = float(gaps[b, t])
                time_min += gap_min
                if idx in last_seen_min:
                    t_days = max(0.0, (time_min - last_seen_min[idx]) / MIN_PER_DAY)
                else:
                    t_days = 0.0
                r = right_counts.get(idx, 0)
                w = wrong_counts.get(idx, 0)
                fv = HLRModel.default_features(r, w, difficulty_map.get(diff_code, None))
                p_hat, _ = model.predict(t_days, fv)
                if t > 0:
                    total_loss += bce_loss(p_hat, y)
                    total_count += 1
                model.train_from_observation(fv, t_days, y >= 0.5)
                last_seen_min[idx] = time_min
                if y >= 0.5:
                    right_counts[idx] = r + 1
                else:
                    wrong_counts[idx] = w + 1
    return total_loss / max(1, total_count)


def save_logs_and_plots(history: List[Dict[str, float]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'training_log.csv')
    keys = sorted(set().union(*[h.keys() for h in history]))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch'] + keys)
        writer.writeheader()
        for i, h in enumerate(history, start=1):
            row = {'epoch': i}
            row.update(h)
            writer.writerow(row)

    def plot(name: str, ylabel: str = None):
        xs = list(range(1, len(history) + 1))
        ys = [h.get(name, float('nan')) for h in history]
        plt.figure()
        plt.plot(xs, ys, marker='o')
        plt.title(name)
        plt.xlabel('epoch')
        plt.ylabel(ylabel or name)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'{name}.png'))
        plt.close()

    for k in ['train_loss', 'val_loss', 'val_acc', 'val_auc', 'val_brier', 'val_ece', 'acc_easy', 'acc_medium', 'acc_hard']:
        plot(k)

    # Composite: accs
    xs = list(range(1, len(history) + 1))
    plt.figure(figsize=(8, 5))
    for k in ['val_acc', 'acc_easy', 'acc_medium', 'acc_hard']:
        plt.plot(xs, [h.get(k, float('nan')) for h in history], marker='o', label=k)
    plt.legend(); plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.title('Accuracies over epochs')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'acc_composite.png')); plt.close()



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_sequences', type=int, default=1000)
    ap.add_argument('--seq_len', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--out_dir', type=str, default='runs/hlr_exp1')
    args = ap.parse_args()

    json_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', '2nd Grade Math Questions.json')
    train_loader, val_loader, bank = create_dataloaders(json_path, batch_size=args.batch_size, seq_len=args.seq_len, num_sequences=args.num_sequences)

    difficulty_map = {0: 'easy', 1: 'medium', 2: 'hard'}

    model = HLRModel()

    history: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, difficulty_map)
        val_loss, val_acc, extra = evaluate(model, val_loader, difficulty_map)
        print(f'Epoch {epoch}: train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | AUC={extra.get("auc", float("nan")):.4f}')
        log_row: Dict[str, float] = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_auc': extra.get('auc', float('nan')),
            'val_brier': extra.get('brier', float('nan')),
            'val_ece': extra.get('ece', float('nan')),
            'acc_easy': extra.get('acc_easy', float('nan')),
            'acc_medium': extra.get('acc_medium', float('nan')),
            'acc_hard': extra.get('acc_hard', float('nan')),
        }
        history.append(log_row)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.out_dir)
    save_logs_and_plots(history, out_dir)


if __name__ == '__main__':
    main()
