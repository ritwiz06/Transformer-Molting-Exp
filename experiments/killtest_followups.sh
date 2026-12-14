#!/usr/bin/env bash
# Rung 1 kill test, stage 2 of 2: for every finished core of one seed, submit
#   - a transplant to the new domain (Vietnamese)            -> Figure 1
#   - a transplant to the same domain (FineWeb-Edu)          -> control C1
#   - the in-context learning probes                         -> Figure 2
# plus the two baselines that need no pretrained core (random core, scratch).
# Runs that already finished, or whose run directory already exists (queued or
# running), are skipped, so this script is safe to re-run.
#
#     DRY_RUN=1 bash experiments/killtest_followups.sh 0
#     bash experiments/killtest_followups.sh 0
set -euo pipefail
source "$(dirname "$0")/killtest_common.sh"

SEED="${1:-0}"
mkdir -p logs/slurm

transplant() {  # transplant <run_name> <args...>
    local name="$1"
    shift
    if [[ -d "runs/${name}" ]]; then
        echo "skip ${name}: run directory exists" >&2
        return
    fi
    submit slurm/transplant.sbatch --run_name "$name" --tokens "$TX_TOKENS" --seed "$SEED" "$@"
    # Claim the name now, so re-running this script while the job is queued skips it.
    [[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "runs/${name}"
}

for arm in "${ARM_NAMES[@]}"; do
    run="${arm}_s${SEED}"
    core="runs/${run}/final.pt"
    if [[ ! -f "$core" ]]; then
        echo "wait ${run}: core not finished" >&2
        continue
    fi
    for domain in "${DOMAINS[@]}"; do
        transplant "tx_${domain}_${run}" --core "$core" --data_path "data/${domain}" --label "$arm"
    done
    if [[ ! -f "runs/${run}/probes.json" && ! -f "runs/${run}/.probe_submitted" ]]; then
        submit slurm/probe.sbatch "$core" --data_path data/fineweb-edu
        [[ "${DRY_RUN:-0}" == "1" ]] || touch "runs/${run}/.probe_submitted"
    fi
done

shape="runs/standard_s${SEED}/final.pt"
if [[ -f "$shape" ]]; then
    for domain in "${DOMAINS[@]}"; do
        transplant "tx_${domain}_random_core_s${SEED}" --core random --like "$shape" \
            --data_path "data/${domain}" --label random_core
        transplant "tx_${domain}_scratch_s${SEED}" --core random --like "$shape" \
            --reinit none --train all --data_path "data/${domain}" --label scratch
    done
fi
