"""
Train PHOENIX on the XJTU battery dataset.

Usage:
    python train_xjtu.py --data_root data/XJTU_data --save_root results/XJTU

For each of the six aging protocols in XJTU, the model is trained and
evaluated across 10 fixed random seeds, matching the experimental setup
described in the paper.
"""
import os
import random
import argparse

import numpy as np
import torch

from dataloader.dataloader import XJTUdata
from model.phoenix import PINN

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

SEEDS = [42, 123, 2026, 7, 99, 314, 2718, 888, 1001, 777]
BATCH_NAMES = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)
    print(f"Seed fixed: {seed}")


def load_data(args):
    """
    Split the CSVs for the current protocol into train/test by file name:
    files containing '4' or '8' are held out as the test set.
    """
    data = XJTUdata(root=args.data_root, args=args)
    train_list, test_list = [], []

    for file in os.listdir(args.data_root):
        if args.batch in file:
            if '4' in file or '8' in file:
                test_list.append(os.path.join(args.data_root, file))
            else:
                train_list.append(os.path.join(args.data_root, file))

    train_loader = data.read_all(specific_path_list=train_list)
    test_loader = data.read_all(specific_path_list=test_list)

    return {
        'train': train_loader['train_2'],
        'valid': train_loader['valid_2'],
        'test': test_loader['test_3'],
    }


def get_args():
    parser = argparse.ArgumentParser('PHOENIX training on the XJTU dataset')

    # Data
    parser.add_argument('--data_root', type=str, default='data/XJTU_data',
                         help='path to the folder containing the XJTU CSV files')
    parser.add_argument('--save_root', type=str, default='results/XJTU',
                         help='root folder to save logs, checkpoints, and predictions')
    parser.add_argument('--batch', type=str, default='2C', choices=BATCH_NAMES,
                         help='which XJTU aging protocol to use (overwritten by the main loop)')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--normalization_method', type=str, default='min-max', choices=['min-max', 'z-score'])
    parser.add_argument('--noise_std', type=float, default=0.0, help='std of Gaussian noise added to SOH')

    # Optimization schedule
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--early_stop', type=int, default=30)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=0.002)
    parser.add_argument('--lr', type=float, default=0.01, help='base (post-warmup) learning rate')
    parser.add_argument('--final_lr', type=float, default=0.0002)
    parser.add_argument('--lr_F', type=float, default=0.001, help='learning rate for the Gating Network and PDE Expert')

    # Model
    parser.add_argument('--F_layers_num', type=int, default=3, help='number of layers in the PDE Expert')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='hidden width of the PDE Expert')

    # Loss weights
    parser.add_argument('--alpha', type=float, default=1.0, help='weight of the physics residual loss (L_pde)')
    parser.add_argument('--beta', type=float, default=0.15, help='weight of the monotonicity penalty (L_mono)')

    # Logging
    parser.add_argument('--log_dir', type=str, default='logging.txt')
    parser.add_argument('--save_folder', type=str, default=None)  # set per-run inside main()

    return parser.parse_args()


def main():
    args = get_args()

    for batch in BATCH_NAMES:
        setattr(args, 'batch', batch)

        for run_idx, seed in enumerate(SEEDS, start=1):
            set_seed(seed)

            save_folder = os.path.join(args.save_root, f'{batch}', f'run_{run_idx}')
            os.makedirs(save_folder, exist_ok=True)
            setattr(args, 'save_folder', save_folder)

            dataloaders = load_data(args)
            model = PINN(args)
            model.Train(
                trainloader=dataloaders['train'],
                validloader=dataloaders['valid'],
                testloader=dataloaders['test'],
            )


if __name__ == '__main__':
    main()
