#!/bin/bash
#SBATCH --job-name=molt-transplant
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -e logs/slurm/%x-%j.err
#SBATCH --export=NONE
#
# One core-transplant run. All arguments go to `python -m molting.transplant`.
#     sbatch slurm/transplant.sbatch --core runs/standard_s0/final.pt \
#         --data_path data/fineweb2-vie --label standard --run_name tx_vie_standard_s0
set -euo pipefail

# Conda activation scripts can reference unset variables, so relax -u around them.
set +u
module load mamba/latest
source activate "${ENV_NAME:-molting}"
set -u
cd "$SLURM_SUBMIT_DIR"

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date -Is)"
# Shards are read into memory once: random reads from scratch are too slow (D-038).
python -m molting.transplant --compile --data_in_memory "$@"
