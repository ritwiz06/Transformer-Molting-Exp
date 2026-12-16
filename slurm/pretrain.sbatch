#!/bin/bash
#SBATCH --job-name=molt-pretrain
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -e logs/slurm/%x-%j.err
#SBATCH --export=NONE
#
# Pretrain one arm on one A100.
#     sbatch slurm/pretrain.sbatch --preset d12 --run_name standard_s0 --molt.target none
# All arguments go to `python -m molting.train`. Re-submitting the same command resumes
# from runs/<run_name>/ckpt_last.pt, so a job that hits its time limit loses at most
# train.ckpt_every steps.
# 6 hours: a d12 core takes about 4 (D-038), and two 6-hour jobs fit the class QOS's
# 960 GPU-minutes per user (D-039, D-041).
set -euo pipefail

# Conda activation scripts can reference unset variables, so relax -u around them.
set +u
module load mamba/latest
source activate "${ENV_NAME:-molting}"
set -u
cd "$SLURM_SUBMIT_DIR"

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Shards are read into memory once (about 20 GB for FineWeb-Edu, inside --mem): random
# reads from scratch are too slow to keep the GPU busy (D-038).
python -m molting.train --train.compile true --data.in_memory true "$@"
