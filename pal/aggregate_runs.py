import os
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt


def read_history(csv_path: str):
    rows = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (float(v) if k != 'epoch' else int(v)) for k, v in row.items()})
    return rows


def aggregate(csv_paths, out_dir: str, label: str):
    os.makedirs(out_dir, exist_ok=True)
    runs = [read_history(p) for p in csv_paths]
    min_len = min(len(r) for r in runs)
    keys = [k for k in runs[0][0].keys() if k != 'epoch']

    xs = list(range(1, min_len + 1))
    for key in keys:
        arr = np.array([[r[i][key] for i in range(min_len)] for r in runs], dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        plt.figure(figsize=(8, 5))
        plt.plot(xs, mean, label=f'{label} mean', color='tab:blue')
        plt.fill_between(xs, mean - std, mean + std, color='tab:blue', alpha=0.2, label='±1σ')
        plt.title(f'{key} (mean±std over {len(runs)} seeds)')
        plt.xlabel('epoch'); plt.ylabel(key); plt.legend(); plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, f'agg_{key}.png')); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csvs', nargs='+', required=True)
    ap.add_argument('--out_dir', default='runs/aggregate')
    ap.add_argument('--label', default='SAKT')
    args = ap.parse_args()
    aggregate(args.csvs, args.out_dir, args.label)


if __name__ == '__main__':
    main()
