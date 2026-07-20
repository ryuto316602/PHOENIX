# PHOENIX

Official implementation of **PHOENIX: A Physics-Integrated Mixture-of-Experts
Framework for High-Fidelity Battery SOH Estimation** (IEEE SMC 2026).

This repository contains the implementation of the proposed PHOENIX
framework only. Baseline models used for comparison in the paper
(MLP, KAN, LSTM, GRU, Transformer, Mamba, baseline PINN) are not included.

## Architecture

<img width="6299" height="3031" alt="SMC_Model" src="https://github.com/user-attachments/assets/dc21b61a-f1c4-4d8f-99d2-b76405ca3fde" />

PHOENIX decouples SOH estimation into three specialized experts — a Data
Expert for high-fidelity fitting, a Monotonicity Expert for physics-
consistent degradation, and a PDE Expert that computes physics residuals —
integrated via a Gating Network that adaptively balances their outputs.


## Repository structure

```
PHOENIX/
├── model/
│   └── phoenix.py       # Data Expert, Monotonicity Expert, Gating Network,
│                         # PDE Expert, and the PINN training wrapper
├── dataloader/
│   └── dataloader.py     # XJTU / TJU dataset loading and preprocessing
├── utils/
│   └── util.py            # Logging, metrics, LR scheduler
├── train_xjtu.py          # Training entry point for the XJTU dataset
├── train_tju.py           # Training entry point for the TJU dataset
├── evaluate.py            # Aggregates predictions across seeds into MAE/RMSE tables
├── setup_env.sh           # One-shot conda environment setup
├── environment.yml        # Conda environment file (Python 3.10.18)
└── requirements.txt       # pip dependencies (torch==2.1.2, ...)
```

## Installation

This repository was developed and tested with the software stack reported
in the paper: **Python 3.10.18, PyTorch 2.1.2, CUDA 12.1**.

### Option A: one-shot setup script (conda)

```bash
bash setup_env.sh
conda activate phoenix
```

### Option B: conda environment file

```bash
conda env create -f environment.yml
conda activate phoenix
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
```

### Option C: manual pip install (any Python 3.10 environment)

```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Verify

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
# expected: 2.1.2 True 12.1
```

If you don't have a CUDA 12.1-compatible GPU driver, install the CPU-only
build of PyTorch instead (`pip install torch==2.1.2`), though training will
be substantially slower.

## Data

Download the [XJTU](https://github.com/wang-fujin/PINN4SOH) and
[TJU](https://zenodo.org/record/6379165) battery datasets and place the
extracted CSV files as follows:

```
data/
├── XJTU_data/
│   ├── 2C_battery-1.csv
│   ├── ...
└── TJU_data/
    ├── Dataset_1_NCA_battery/
    ├── Dataset_2_NCM_battery/
    └── Dataset_3_NCM_NCA_battery/
```

## Training

```bash
python train_xjtu.py --data_root data/XJTU_data --save_root results/XJTU
python train_tju.py  --data_root data/TJU_data  --save_root results/TJU
```

Each script trains and evaluates PHOENIX on every batch/protocol of the
corresponding dataset, repeated across 10 fixed random seeds
(42, 123, 2026, 7, 99, 314, 2718, 888, 1001, 777), matching the setup
described in the paper. For each run, training logs, the best checkpoint
(`model.pth`), and the corresponding test predictions
(`true_label.npy`, `pred_label.npy`) are saved under `--save_root`.

## Evaluation

Once all seeds have finished training, aggregate the saved predictions into
the paper-style MAE / RMSE (mean ± std) summary table:

```bash
python evaluate.py --results_root results/XJTU --batches 2C 3C R2.5 R3 RW satellite --output_csv xjtu_summary.csv
python evaluate.py --results_root results/TJU  --batches batch_0 batch_1 batch_2 --output_csv tju_summary.csv
```

This reproduces the per-batch and average MAE/RMSE reported in Table 1 of
the paper (obtained here using only the proposed PHOENIX model; the
baselines compared against in the paper are not included in this
repository).

## Key hyperparameters

| Hyperparameter | Value | Description |
|---|---|---|
| `alpha` | 1.0 | Weight of the physics residual loss $L_{pde}$ |
| `beta` | 0.15 | Weight of the monotonicity penalty within $L_{mono}$ |
| `lambda_anchor` | 0.1 | Weight of the anchor (MAE) term within $L_{mono}$ (fixed in code) |
| `F_layers_num` | 3 | Number of layers in the PDE Expert |
| `F_hidden_dim` | 60 | Hidden width of the PDE Expert |

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{tanigawa2026phoenix,
  title     = {PHOENIX: A Physics-Integrated Mixture-of-Experts Framework for High-Fidelity Battery SOH Estimation},
  author    = {Tanigawa, Ryuto and Geng, Yingrui and Kaneko, Hayata and Ishibashi, Ryuto and Li, Qi and Meng, Lin},
  booktitle = {2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  year      = {2026}
}
```
