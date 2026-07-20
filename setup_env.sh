#!/usr/bin/env bash
# Sets up a conda environment matching the paper's software stack:
# Python 3.10.18, PyTorch 2.1.2, CUDA 12.1.
#
# Usage:
#   bash setup_env.sh
#
# Requires conda (or miniconda/mambaforge) to be installed and on PATH.

set -e

ENV_NAME="phoenix"

echo "Creating conda environment '${ENV_NAME}' with Python 3.10.18 ..."
conda create -n "${ENV_NAME}" python=3.10.18 -y

echo "Installing PyTorch 2.1.2 (CUDA 12.1) ..."
conda run -n "${ENV_NAME}" pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121

echo "Installing remaining dependencies ..."
conda run -n "${ENV_NAME}" pip install numpy pandas scikit-learn

echo ""
echo "Done. Activate with:"
echo "    conda activate ${ENV_NAME}"
echo ""
echo "Verify with:"
echo "    python -c \"import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)\""
