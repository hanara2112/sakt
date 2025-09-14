import os
import argparse
import csv
import matplotlib.pyplot as plt


def read_best(csv_path: str, metric: str = 'val_auc', higher_is_better: bool = True):
    best = None
    best_row = None
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                val = float(row[metric])
            except Exception:
                continue
            if best is None or (val > best if higher_is_better else val < best):
                best = val
                best_row = row
    return best_row


def main():
    ap = argparse.ArgumentParser()
    # Two-model mode (backward compatible)
    ap.add_argument('--sakt_csv')
    ap.add_argument('--hlr_csv')
    # Multi-model mode
    ap.add_argument('--csvs', nargs='*', help='List of CSV paths for multiple models')
    ap.add_argument('--names', nargs='*', help='Display names for the models (same order as csvs)')
    ap.add_argument('--out', default='runs/scorecard.png')
    ap.add_argument('--metric', default='val_auc', choices=['val_auc', 'val_loss'])
    args = ap.parse_args()

    def getf(row, k):
        try:
            return float(row.get(k, 'nan'))
        except Exception:
            return float('nan')

    metrics = ['val_auc', 'val_acc', 'val_ece']

    if args.csvs:
        assert args.names and len(args.csvs) == len(args.names), 'csvs and names must be provided with equal length'
        rows = [read_best(p, metric=args.metric, higher_is_better=(args.metric == 'val_auc')) for p in args.csvs]
        vals = [[getf(r, m) for m in metrics] for r in rows]
        # Plot grouped bars: one group per metric, bars per model
        num_models = len(args.csvs)
        xs = list(range(len(metrics)))
        total_width = 0.8
        bar_w = total_width / max(1, num_models)
        offsets = [(-total_width/2 + (i + 0.5) * bar_w) for i in range(num_models)]
        plt.figure(figsize=(max(7, 2 + 2 * num_models), 4))
        for i in range(num_models):
            plt.bar([x + offsets[i] for x in xs], [vals[i][j] for j in range(len(metrics))], width=bar_w, label=args.names[i])
        plt.xticks(xs, metrics)
        plt.ylabel('score')
        plt.title('Best-epoch scorecard (AUC, Acc higher is better; ECE lower)')
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        plt.savefig(args.out)
        print('Scorecard saved to', args.out)
        for name, v in zip(args.names, vals):
            print(f'{name} best:', {m: s for m, s in zip(metrics, v)})
        return

    # Fallback: two-model mode
    assert args.sakt_csv and args.hlr_csv, 'Provide --sakt_csv and --hlr_csv for two-model mode, or --csvs/--names for multi-model mode'

    sakt_best = read_best(args.sakt_csv, metric=args.metric, higher_is_better=(args.metric == 'val_auc'))
    hlr_best = read_best(args.hlr_csv, metric=args.metric, higher_is_better=(args.metric == 'val_auc'))

    sakt_vals = [getf(sakt_best, m) for m in metrics]
    hlr_vals = [getf(hlr_best, m) for m in metrics]

    plt.figure(figsize=(7, 4))
    xs = range(len(metrics))
    width = 0.35
    plt.bar([x - width/2 for x in xs], sakt_vals, width=width, label='SAKT')
    plt.bar([x + width/2 for x in xs], hlr_vals, width=width, label='HLR')
    plt.xticks(xs, metrics)
    plt.ylabel('score')
    plt.title('Best-epoch scorecard (AUC, Acc higher is better; ECE lower)')
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out)
    print('Scorecard saved to', args.out)
    print('SAKT best:', {m: v for m, v in zip(metrics, sakt_vals)})
    print('HLR best:', {m: v for m, v in zip(metrics, hlr_vals)})


if __name__ == '__main__':
    main()
