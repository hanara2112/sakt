import os
import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

from .data_sakt import create_dataloaders
from .sakt import SAKT

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def collect_val(model, loader):
    model.eval()
    probs = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(DEVICE)
            p = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'])
            mask = torch.zeros_like(batch['correctness'])
            mask[:, 1:] = 1.0
            probs.append(p[mask > 0].detach().cpu())
            labels.append(batch['correctness'][mask > 0].detach().cpu())
    return torch.cat(probs), torch.cat(labels)


def plot_confusion(probs, labels, out_path):
    preds = (probs > 0.5).int().numpy()
    y = labels.int().numpy()
    cm = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['0', '1'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['0', '1'])
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center', color='black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def plot_reliability(probs, labels, out_path, n_bins=10):
    p = probs.numpy(); y = labels.numpy()
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    confs = []; accs = []
    for i in range(n_bins):
        sel = (p >= bins[i]) & (p < bins[i + 1]) if i < n_bins - 1 else (p >= bins[i]) & (p <= bins[i + 1])
        if sel.sum() == 0:
            confs.append(np.nan); accs.append(np.nan)
        else:
            confs.append(p[sel].mean()); accs.append((p[sel] > 0.5).astype(float).mean() == 1.0 and y[sel].mean() or (p[sel] > 0.5).astype(float).mean())
            # Simpler: empirical accuracy using thresholded preds
            accs[-1] = ( (p[sel] > 0.5).astype(float) == y[sel] ).mean()
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], '--', color='gray', label='perfect')
    plt.plot(confs, accs, marker='o', label='empirical')
    plt.xlabel('confidence (mean p)'); plt.ylabel('accuracy'); plt.title('Reliability diagram')
    plt.legend(); plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def plot_prob_hist(probs, out_path):
    p = probs.numpy()
    plt.figure(figsize=(6, 4))
    plt.hist(p, bins=20, range=(0, 1), color='tab:blue', alpha=0.8)
    plt.xlabel('predicted probability'); plt.ylabel('count'); plt.title('Probability histogram')
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_sequences', type=int, default=1000)
    ap.add_argument('--seq_len', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--out_dir', type=str, default='runs/diagnostics')
    args = ap.parse_args()

    json_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', '2nd Grade Math Questions.json')
    _, val_loader, bank = create_dataloaders(json_path, batch_size=args.batch_size, seq_len=args.seq_len, num_sequences=args.num_sequences)

    model = SAKT(num_items=len(bank), d_model=128, num_heads=4, dropout=0.2, text_input_dim=384).to(DEVICE)
    # Optionally load a trained state if present
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'sakt.pt')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    probs, labels = collect_val(model, val_loader)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    plot_confusion(probs, labels, os.path.join(out_dir, 'confusion_matrix.png'))
    plot_reliability(probs, labels, os.path.join(out_dir, 'reliability.png'))
    plot_prob_hist(probs, os.path.join(out_dir, 'prob_hist.png'))


if __name__ == '__main__':
    main()
