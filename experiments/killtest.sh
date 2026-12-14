#!/usr/bin/env bash
# Rung 1 kill test, stage 1 of 2 (docs/03_EXPERIMENT_PLAN.md): submit the six
# pretraining arms at d12 on FineWeb-Edu for one seed.
#
#     DRY_RUN=1 bash experiments/killtest.sh 0     # print the sbatch commands only
#     bash experiments/killtest.sh 0               # submit seed 0
#
# When the cores have finished (runs/<arm>_s<seed>/final.pt exists), run stage 2:
#     bash experiments/killtest_followups.sh 0
# Stage 2 is separate on purpose: if a pretraining job times out and is resubmitted
# (it resumes from its checkpoint), no dependent job is left waiting on a dead job id.
set -euo pipefail
source "$(dirname "$0")/killtest_common.sh"

SEED="${1:-0}"
mkdir -p logs/slurm
for i in "${!ARM_NAMES[@]}"; do
    arm="${ARM_NAMES[$i]}"
    run="${arm}_s${SEED}"
    if [[ -f "runs/${run}/final.pt" ]]; then
        echo "skip ${run}: already finished" >&2
        continue
    fi
    # shellcheck disable=SC2206  # word splitting of the flag string is intended
    flags=(${ARM_FLAGS[$i]})
    submit slurm/pretrain.sbatch "${PRETRAIN_COMMON[@]}" --train.seed "$SEED" "${flags[@]}" \
        --run_name "$run" --notes "killtest arm=${arm} seed=${SEED}"
done
