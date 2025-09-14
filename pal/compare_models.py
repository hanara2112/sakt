import os
import argparse
import csv
import matplotlib.pyplot as plt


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


def plot_compare(runA_csv: str, runB_csv: str, out_dir: str, nameA: str, nameB: str):
    os.makedirs(out_dir, exist_ok=True)
    A = read_history(runA_csv)
    B = read_history(runB_csv)
    xsA = [int(r['epoch']) for r in A]
    xsB = [int(r['epoch']) for r in B]

    def line(metric: str, ylabel: str = None):
        plt.figure(figsize=(8, 5))
        if metric in A[0]:
            plt.plot(xsA, [r.get(metric, float('nan')) for r in A], marker='o', label=f'{nameA}')
        if metric in B[0]:
            plt.plot(xsB, [r.get(metric, float('nan')) for r in B], marker='s', label=f'{nameB}')
        plt.title(metric)
        plt.xlabel('epoch')
        plt.ylabel(ylabel or metric)
        plt.legend(); plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, f'compare_{metric}.png')); plt.close()

    for m in ['val_acc', 'val_auc', 'val_brier', 'val_ece', 'val_loss', 'acc_easy', 'acc_medium', 'acc_hard']:
        line(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runA_csv', required=True)
    ap.add_argument('--runB_csv', required=True)
    ap.add_argument('--out_dir', default='runs/compare')
    ap.add_argument('--nameA', default='SAKT')
    ap.add_argument('--nameB', default='HLR')
    args = ap.parse_args()
    plot_compare(args.runA_csv, args.runB_csv, args.out_dir, args.nameA, args.nameB)


if __name__ == '__main__':
    main()
