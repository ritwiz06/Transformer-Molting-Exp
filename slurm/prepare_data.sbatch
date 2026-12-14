#!/bin/bash
#SBATCH --job-name=molt-data
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0-08:00:00
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -e logs/slurm/%x-%j.err
#SBATCH --export=NONE
#
# Tokenize a dataset on CPU nodes. All arguments go to `python -m molting.prepare_data`.
#     sbatch slurm/prepare_data.sbatch --preset fineweb-edu
#     sbatch slurm/prepare_data.sbatch --preset fineweb2-vie --max_tokens 300000000
# Keep large data on scratch:  mkdir -p /scratch/$USER/molting-data && ln -s /scratch/$USER/molting-data data
set -euo pipefail

# Conda activation scripts can reference unset variables, so relax -u around them.
set +u
module load mamba/latest
source activate "${ENV_NAME:-molting}"
set -u
cd "$SLURM_SUBMIT_DIR"

export HF_HOME="/scratch/${USER}/hf_cache"
python -m molting.prepare_data "$@"
