"""
Aggregate saved predictions across the 10 random seeds into the
paper-style MAE / RMSE (mean +/- std) summary tables.

Usage:
    python evaluate.py --results_root results/XJTU --batches 2C 3C R2.5 R3 RW satellite
    python evaluate.py --results_root results/TJU  --batches batch_0 batch_1 batch_2

Expects the directory structure produced by train_xjtu.py / train_tju.py:

    results_root/
    ├── <batch_name>/
    │   ├── run_1/
    │   │   ├── true_label.npy
    │   │   └── pred_label.npy
    │   ├── run_2/
    │   │   ...
    │   └── run_10/
    ...
"""
import os
import argparse

import numpy as np
import pandas as pd
from sklearn import metrics


def eval_metrix(true_label, pred_label):
    MAE = metrics.mean_absolute_error(true_label, pred_label)
    MSE = metrics.mean_squared_error(true_label, pred_label)
    RMSE = np.sqrt(MSE)
    return MAE, RMSE


def evaluate_batch(results_root, batch_name, num_runs=10):
    """
    Compute per-run MAE/RMSE for one batch (e.g. one XJTU protocol or
    one TJU chemistry), then return the mean and std across runs.
    """
    per_run_mae, per_run_rmse = [], []

    for run_idx in range(1, num_runs + 1):
        run_dir = os.path.join(results_root, batch_name, f'run_{run_idx}')
        true_path = os.path.join(run_dir, 'true_label.npy')
        pred_path = os.path.join(run_dir, 'pred_label.npy')

        if not (os.path.exists(true_path) and os.path.exists(pred_path)):
            print(f"[Warning] Missing predictions for {run_dir}, skipping.")
            continue

        true_label = np.load(true_path).reshape(-1)
        pred_label = np.load(pred_path).reshape(-1)

        mae, rmse = eval_metrix(true_label, pred_label)
        per_run_mae.append(mae)
        per_run_rmse.append(rmse)

    if len(per_run_mae) == 0:
        return None

    return {
        'batch': batch_name,
        'MAE_mean': np.mean(per_run_mae),
        'MAE_std': np.std(per_run_mae),
        'RMSE_mean': np.mean(per_run_rmse),
        'RMSE_std': np.std(per_run_rmse),
        'num_runs_found': len(per_run_mae),
    }


def main():
    parser = argparse.ArgumentParser('Aggregate PHOENIX results across seeds')
    parser.add_argument('--results_root', type=str, required=True,
                         help='e.g. results/XJTU or results/TJU')
    parser.add_argument('--batches', type=str, nargs='+', required=True,
                         help='batch/protocol folder names to aggregate, '
                              'e.g. 2C 3C R2.5 R3 RW satellite (XJTU) '
                              'or batch_0 batch_1 batch_2 (TJU)')
    parser.add_argument('--num_runs', type=int, default=10,
                         help='number of seeds/runs per batch')
    parser.add_argument('--output_csv', type=str, default=None,
                         help='optional path to save the summary table as CSV')
    args = parser.parse_args()

    rows = []
    for batch_name in args.batches:
        result = evaluate_batch(args.results_root, batch_name, args.num_runs)
        if result is not None:
            rows.append(result)

    if not rows:
        print("No results found. Check --results_root and --batches.")
        return

    df = pd.DataFrame(rows)
    overall = {
        'batch': 'AVG.',
        'MAE_mean': df['MAE_mean'].mean(),
        'MAE_std': df['MAE_std'].mean(),
        'RMSE_mean': df['RMSE_mean'].mean(),
        'RMSE_std': df['RMSE_std'].mean(),
        'num_runs_found': df['num_runs_found'].sum(),
    }
    df = pd.concat([df, pd.DataFrame([overall])], ignore_index=True)

    pd.set_option('display.float_format', lambda x: f'{x:.4f}')
    print(df.to_string(index=False))

    if args.output_csv is not None:
        df.to_csv(args.output_csv, index=False)
        print(f"\nSaved summary to {args.output_csv}")


if __name__ == '__main__':
    main()
