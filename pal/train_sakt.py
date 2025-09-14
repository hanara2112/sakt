import math
import os
import argparse
from typing import Tuple, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import matplotlib.pyplot as plt
import csv

from .data_sakt import create_dataloaders
from .sakt import SAKT
from .saint import SAINT
from .hybrid import SAKTHLRHybrid
from .hlr import HLRModel


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def brier_score(probs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    return float(((probs - labels) ** 2 * mask).sum().item() / max(1.0, mask.sum().item()))


def auc_score(probs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        p = probs[mask > 0].detach().cpu().numpy()
        y = labels[mask > 0].detach().cpu().numpy()
        if len(set(y.tolist())) < 2:
            return float('nan')
        return float(roc_auc_score(y, p))
    except Exception:
        return float('nan')


def ece_score(probs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, n_bins: int = 10) -> float:
    p = probs[mask > 0].detach().cpu()
    y = labels[mask > 0].detach().cpu()
    if p.numel() == 0:
        return float('nan')
    bins = torch.linspace(0, 1, steps=n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        sel = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if sel.sum() == 0:
            continue
        conf = p[sel].mean()
        acc = (p[sel] > 0.5).float().eq(y[sel]).float().mean()
        ece += (sel.float().mean() * (conf - acc).abs()).item()
    return float(ece)


def temperature_scale(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    # Optimize scalar T>0 to minimize BCE on validation
    T = torch.ones(1, device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)
    bce = nn.BCEWithLogitsLoss(reduction='none')

    def closure():
        opt.zero_grad()
        loss = (bce(logits / T.clamp_min(1e-4), labels) * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp_min(1e-4).item())


def compute_hlr_probs_for_batch(hlr_model: HLRModel, batch: Dict[str, torch.Tensor], difficulty_map: Dict[int, str]) -> torch.Tensor:
    """Compute HLR p_hat per step for a batch without updating weights.

    Mirrors the logic in train_hlr_baseline.evaluate: sequentially accumulate
    counts and last seen times within each sequence.
    """
    device = batch['item_ids'].device
    item_ids = batch['item_ids'].detach().cpu().numpy()
    diffs = batch['difficulties'].detach().cpu().numpy()
    correctness = batch['correctness'].detach().cpu().numpy()
    gaps = batch['time_gaps'].detach().cpu().numpy()
    B, T = item_ids.shape
    MIN_PER_DAY = 60.0 * 24.0
    out = torch.zeros((B, T), dtype=torch.float32)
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
            p_hat, _ = hlr_model.predict(t_days, fv)
            out[b, t] = float(p_hat)
            # update state using observed outcome (no weight updates)
            last_seen_min[idx] = time_min
            if y >= 0.5:
                right_counts[idx] = r + 1
            else:
                wrong_counts[idx] = w + 1
    return out.to(device)


def train_hlr_warmup(hlr_model: HLRModel, loader, difficulty_map: Dict[int, str], epochs: int = 1) -> None:
    for _ in range(epochs):
        for batch in loader:
            item_ids = batch['item_ids'].numpy()
            diffs = batch['difficulties'].numpy()
            correctness = batch['correctness'].numpy()
            gaps = batch['time_gaps'].numpy()
            B, T = item_ids.shape
            MIN_PER_DAY = 60.0 * 24.0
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
                    hlr_model.train_from_observation(fv, t_days, y >= 0.5)
                    last_seen_min[idx] = time_min
                    if y >= 0.5:
                        right_counts[idx] = r + 1
                    else:
                        wrong_counts[idx] = w + 1


def evaluate(model, loader, temp: float = 1.0, model_type: str = 'sakt', hlr_model: Optional[HLRModel] = None, difficulty_map: Optional[Dict[int, str]] = None) -> Tuple[float, float, Dict[str, float]]:
    model.eval()
    loss_fn = nn.BCELoss(reduction='none')
    total_loss = 0.0
    total_correct = 0
    total = 0

    all_probs = []
    all_labels = []
    all_masks = []
    all_diffs = []

    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(DEVICE)
            if model_type == 'hybrid':
                assert hlr_model is not None and difficulty_map is not None
                hlr_probs = compute_hlr_probs_for_batch(hlr_model, batch, difficulty_map)
                logits = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], hlr_probs=hlr_probs, return_logits=True)
            else:
                logits = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], return_logits=True)
            p = torch.sigmoid(logits / temp)
            mask = torch.zeros_like(batch['correctness'])
            mask[:, 1:] = 1.0
            losses = loss_fn(p, batch['correctness']) * mask
            total_loss += float(losses.sum())
            preds = (p > 0.5).float()
            total_correct += int(((preds == batch['correctness']) * mask).sum().item())
            total += int(mask.sum().item())

            all_probs.append(p)
            all_labels.append(batch['correctness'])
            all_masks.append(mask)
            all_diffs.append(batch['difficulties'])

    probs = torch.cat(all_probs, dim=0)
    labels = torch.cat(all_labels, dim=0)
    masks = torch.cat(all_masks, dim=0)
    diffs = torch.cat(all_diffs, dim=0)

    metrics: Dict[str, float] = {}
    metrics['brier'] = brier_score(probs, labels, masks)
    metrics['auc'] = auc_score(probs, labels, masks)
    metrics['ece'] = ece_score(probs, labels, masks)

    for name, code in [('easy', 0), ('medium', 1), ('hard', 2)]:
        sel = (diffs == code) & (masks > 0)
        if sel.sum() > 0:
            acc = (probs[sel] > 0.5).float().eq(labels[sel]).float().mean().item()
            metrics[f'acc_{name}'] = float(acc)

    avg_loss = total_loss / max(1, total)
    avg_acc = total_correct / max(1, total)
    return avg_loss, avg_acc, metrics


def save_logs_and_plots(history: List[Dict[str, float]], out_dir: str, minimal: bool = True) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # CSV
    csv_path = os.path.join(out_dir, 'training_log.csv')
    keys = sorted(set().union(*[h.keys() for h in history]))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch'] + keys)
        writer.writeheader()
        for i, h in enumerate(history, start=1):
            row = {'epoch': i}
            row.update(h)
            writer.writerow(row)

    # Minimal plots only by default
    xs = list(range(1, len(history) + 1))

    def plot_line(name: str) -> None:
        ys = [h.get(name, float('nan')) for h in history]
        plt.figure()
        plt.plot(xs, ys, marker='o')
        plt.title(name)
        plt.xlabel('epoch')
        plt.ylabel(name)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'{name}.png'))
        plt.close()

    # Always plot these three core metrics
    for m in ['val_acc', 'val_auc', 'val_ece']:
        plot_line(m)

    # Composite: accuracies
    plt.figure(figsize=(8, 5))
    for key in ['val_acc', 'acc_easy', 'acc_medium', 'acc_hard']:
        if key in history[0]:
            plt.plot(xs, [h.get(key, float('nan')) for h in history], marker='o', label=key)
    plt.title('Accuracies over epochs')
    plt.xlabel('epoch')
    plt.ylabel('accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'acc_composite.png'))
    plt.close()

    # Composite: val_loss vs val_auc (two axes)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    if 'val_loss' in history[0]:
        ax1.plot(xs, [h.get('val_loss', float('nan')) for h in history], color='tab:red', marker='o', label='val_loss')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('val_loss', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax2 = ax1.twinx()
    ax2.plot(xs, [h.get('val_auc', float('nan')) for h in history], color='tab:blue', marker='s', label='val_auc')
    ax2.set_ylabel('val_auc', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'loss_auc_composite.png'))
    plt.close(fig)

    if not minimal:
        # Optional extras if ever needed
        for m in ['train_loss', 'val_brier']:
            if m in history[0]:
                plot_line(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_sequences', type=int, default=1000)
    ap.add_argument('--seq_len', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--out_dir', type=str, default='runs/sakt')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--d_model', type=int, default=96)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--split_type', type=str, default='sequence', choices=['sequence', 'item'])
    ap.add_argument('--early_metric', type=str, default='val_auc', choices=['val_auc', 'val_loss'])
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--model_type', type=str, default='sakt', choices=['sakt', 'saint', 'hybrid'])
    ap.add_argument('--num_layers', type=int, default=2)
    ap.add_argument('--fusion', type=str, default='logit', choices=['logit', 'feature'])
    ap.add_argument('--hlr_warmup_epochs', type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    json_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', '2nd Grade Math Questions.json')
    train_loader, val_loader, bank = create_dataloaders(json_path, batch_size=args.batch_size, seq_len=args.seq_len, num_sequences=args.num_sequences, seed=args.seed, split_type=args.split_type)

    # Build model
    if args.model_type == 'sakt':
        model = SAKT(num_items=len(bank), d_model=args.d_model, num_heads=4, dropout=args.dropout, text_input_dim=384).to(DEVICE)
    elif args.model_type == 'saint':
        model = SAINT(num_items=len(bank), d_model=args.d_model, num_heads=4, num_layers=args.num_layers, dropout=args.dropout, text_input_dim=384).to(DEVICE)
    else:
        model = SAKTHLRHybrid(num_items=len(bank), d_model=args.d_model, num_heads=4, dropout=args.dropout, text_input_dim=384, fuse=args.fusion).to(DEVICE)

    # Optional HLR warmup for hybrid
    hlr_model: Optional[HLRModel] = None
    difficulty_map = {0: 'easy', 1: 'medium', 2: 'hard'}
    if args.model_type == 'hybrid':
        hlr_model = HLRModel()
        train_hlr_warmup(hlr_model, train_loader, difficulty_map, epochs=args.hlr_warmup_epochs)

    opt = Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss(reduction='none')

    history: List[Dict[str, float]] = []
    best_ckpt = None
    best_metric = -float('inf') if args.early_metric == 'val_auc' else float('inf')
    patience_left = args.patience
    best_temp = 1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')
        accum_loss = 0.0
        accum_count = 0.0
        for batch in pbar:
            for k in batch:
                batch[k] = batch[k].to(DEVICE)
            if args.model_type == 'hybrid':
                assert hlr_model is not None
                hlr_probs = compute_hlr_probs_for_batch(hlr_model, batch, difficulty_map)
                p = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], hlr_probs=hlr_probs)
            else:
                p = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'])
            mask = torch.zeros_like(batch['correctness'])
            mask[:, 1:] = 1.0
            losses = loss_fn(p, batch['correctness']) * mask
            loss = losses.sum() / mask.sum().clamp_min(1.0)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            accum_loss += float(loss) * batch['item_ids'].size(0)
            accum_count += batch['item_ids'].size(0)
            pbar.set_postfix({'loss': float(loss)})

        train_loss_epoch = accum_loss / max(1.0, accum_count)

        # Temperature scaling on validation logits each epoch (calibrate then evaluate)
        model.eval()
        all_logits = []
        all_labels = []
        all_masks = []
        with torch.no_grad():
            for batch in val_loader:
                for k in batch:
                    batch[k] = batch[k].to(DEVICE)
                if args.model_type == 'hybrid':
                    assert hlr_model is not None
                    hlr_probs = compute_hlr_probs_for_batch(hlr_model, batch, difficulty_map)
                    logits = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], hlr_probs=hlr_probs, return_logits=True)
                else:
                    logits = model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], return_logits=True)
                mask = torch.zeros_like(batch['correctness']); mask[:, 1:] = 1.0
                all_logits.append(logits)
                all_labels.append(batch['correctness'])
                all_masks.append(mask)
        logits_v = torch.cat(all_logits, dim=0)
        labels_v = torch.cat(all_labels, dim=0)
        masks_v = torch.cat(all_masks, dim=0)
        temp = temperature_scale(logits_v, labels_v, masks_v)

        val_loss, val_acc, extra = evaluate(model, val_loader, temp=temp, model_type=args.model_type, hlr_model=hlr_model, difficulty_map=difficulty_map)

        log_row: Dict[str, float] = {
            'train_loss': train_loss_epoch,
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
        print(f"Val loss: {val_loss:.4f}, Val acc: {val_acc:.4f}, AUC: {log_row['val_auc']:.4f}, Brier: {log_row['val_brier']:.4f}, ECE: {log_row['val_ece']:.4f}, Temp: {temp:.3f}")

        current = log_row['val_auc'] if args.early_metric == 'val_auc' else -log_row['val_loss']
        is_better = current > best_metric
        if is_better:
            best_metric = current
            patience_left = args.patience
            best_ckpt = {k: v.cpu() for k, v in model.state_dict().items()}
            best_temp = temp
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('Early stopping triggered.')
                break

    # Save best model and logs/plots
    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Write history CSV and minimal plots
    save_logs_and_plots(history, out_dir, minimal=True)

    if best_ckpt is not None:
        model.load_state_dict(best_ckpt)
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_fname = 'sakt.pt' if args.model_type == 'sakt' else ('saint.pt' if args.model_type == 'saint' else 'hybrid.pt')
    torch.save(model.state_dict(), os.path.join(model_dir, model_fname))
    with open(os.path.join(out_dir, 'best_temp.txt'), 'w') as f:
        f.write(str(best_temp))


if __name__ == '__main__':
    main()
