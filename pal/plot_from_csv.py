import os
import argparse
import csv
import matplotlib.pyplot as plt
import numpy as np


def read_history(csv_path: str):
    rows = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k != 'epoch':
                    try:
                        row[k] = float(v)
                    except Exception:
                        pass
            rows.append(row)
    return rows


def plot_composites(history, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    xs = [int(r['epoch']) for r in history]

    # Accuracies
    plt.figure(figsize=(8, 5))
    for key in ['val_acc', 'acc_easy', 'acc_medium', 'acc_hard']:
        if key in history[0]:
            ys = [r.get(key, float('nan')) for r in history]
            plt.plot(xs, ys, marker='o', label=key)
    plt.title('Accuracies over epochs')
    plt.xlabel('epoch')
    plt.ylabel('accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'acc_composite.png'))
    plt.close()

    # Loss vs AUC
    fig, ax1 = plt.subplots(figsize=(8, 5))
    if 'val_loss' in history[0]:
        ax1.plot(xs, [r.get('val_loss', float('nan')) for r in history], color='tab:red', marker='o', label='val_loss')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('val_loss', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax2 = ax1.twinx()
    if 'val_auc' in history[0]:
        ax2.plot(xs, [r.get('val_auc', float('nan')) for r in history], color='tab:blue', marker='s', label='val_auc')
    ax2.set_ylabel('val_auc', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'loss_auc_composite.png'))
    plt.close(fig)

    # Calibration
    plt.figure(figsize=(8, 5))
    if 'val_brier' in history[0]:
        plt.plot(xs, [r.get('val_brier', float('nan')) for r in history], label='Brier', marker='o')
    if 'val_ece' in history[0]:
        plt.plot(xs, [r.get('val_ece', float('nan')) for r in history], label='ECE', marker='s')
    plt.title('Calibration metrics')
    plt.xlabel('epoch')
    plt.ylabel('value')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'calibration_composite.png'))
    plt.close()


def plot_heatmaps(history, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    xs = [int(r['epoch']) for r in history]

    # Per-difficulty accuracy heatmap (epochs x difficulties)
    diff_keys = ['acc_easy', 'acc_medium', 'acc_hard']
    mat = np.array([[r.get(k, np.nan) for k in diff_keys] for r in history], dtype=float)
    plt.figure(figsize=(6, max(3, len(xs) * 0.15)))
    im = plt.imshow(mat, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(im, fraction=0.046, pad=0.04, label='accuracy')
    plt.yticks(ticks=np.arange(len(xs)), labels=xs)
    plt.xticks(ticks=np.arange(len(diff_keys)), labels=diff_keys)
    plt.xlabel('difficulty')
    plt.ylabel('epoch')
    plt.title('Per-difficulty accuracy heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'acc_difficulty_heatmap.png'))
    plt.close()

    # Metrics correlation heatmap (across epochs)
    metric_keys = ['val_acc', 'val_auc', 'val_brier', 'val_ece', 'acc_easy', 'acc_medium', 'acc_hard', 'val_loss']
    data = np.array([[r.get(k, np.nan) for k in metric_keys] for r in history], dtype=float)
    # Remove columns with all-nan
    cols = [i for i, k in enumerate(metric_keys) if not np.all(np.isnan(data[:, i]))]
    data = data[:, cols]
    keys = [metric_keys[i] for i in cols]
    if data.shape[1] >= 2:
        # Compute pairwise Pearson on rows (epochs)
        corr = np.corrcoef(data.T)
        plt.figure(figsize=(6 + 0.4 * data.shape[1], 5))
        im = plt.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
        plt.colorbar(im, fraction=0.046, pad=0.04, label='Pearson r')
        plt.xticks(ticks=np.arange(len(keys)), labels=keys, rotation=45, ha='right')
        plt.yticks(ticks=np.arange(len(keys)), labels=keys)
        plt.title('Metric correlation heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'metrics_correlation_heatmap.png'))
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=str, required=True)
    ap.add_argument('--out_dir', type=str, default=None)
    args = ap.parse_args()

    csv_path = args.csv
    out_dir = args.out_dir or os.path.dirname(csv_path)

    hist = read_history(csv_path)
    plot_composites(hist, out_dir)
    plot_heatmaps(hist, out_dir)


if __name__ == '__main__':
    main()
