#!/bin/bash
#SBATCH --job-name=molt-probe
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-00:30:00
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -e logs/slurm/%x-%j.err
#SBATCH --export=NONE
#
# In-context learning probes. All arguments go to `python -m molting.probe`.
#     sbatch slurm/probe.sbatch runs/standard_s0/final.pt --data_path data/fineweb-edu
set -euo pipefail

# Conda activation scripts can reference unset variables, so relax -u around them.
set +u
module load mamba/latest
source activate "${ENV_NAME:-molting}"
set -u
cd "$SLURM_SUBMIT_DIR"

python -m molting.probe "$@"
