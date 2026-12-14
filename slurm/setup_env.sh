#!/usr/bin/env bash
# One-time environment setup on ASU Sol. Run from the repository root on a login node:
#     bash slurm/setup_env.sh
# Creates a mamba environment named "molting" (override with ENV_NAME=...).
set -euo pipefail

ENV_NAME="${ENV_NAME:-molting}"
set +u  # conda/mamba activation scripts can reference unset variables
module load mamba/latest

if ! mamba env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    mamba create -y -n "$ENV_NAME" python=3.11
fi
source activate "$ENV_NAME"
set -u

python -m pip install --upgrade pip
python -m pip install torch              # PyPI CUDA wheels bundle the CUDA runtime
python -m pip install -e ".[data,plot,dev]"

# Record exact versions once, so every later run can be reproduced. Commit this file.
python -m pip freeze --exclude-editable > requirements-lock-sol.txt

mkdir -p logs/slurm
python -c "import torch, molting; print('torch', torch.__version__, '| molting', molting.__version__)"
echo "Environment '$ENV_NAME' ready. CUDA is only visible inside GPU jobs, not on login nodes."
