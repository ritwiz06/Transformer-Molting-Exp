#!/usr/bin/env bash
# Shared definitions for the Rung 1 kill test. Sourced by killtest.sh and
# killtest_followups.sh; edit arms here so both stages stay in sync.

PRESET=d12
TOKENS=2500000000      # 2.5B tokens per core
BATCH=262144           # tokens per step -> 9536 steps; molt every 500 -> 15 molts
TX_TOKENS=200000000    # 200M tokens per transplant curve

PRETRAIN_COMMON=(--preset "$PRESET" --train.total_tokens "$TOKENS"
                 --train.batch_tokens "$BATCH" --data.path data/fineweb-edu)

# Arm name -> molting flags. Order matters only for readability of the queue.
ARM_NAMES=(standard molt_mlp molt_mlp_shrink ctrl_attn ctrl_random ctrl_dormant)
ARM_FLAGS=(
    "--molt.target none"
    "--molt.target mlp --molt.every 500"
    "--molt.target mlp --molt.every 500 --molt.shrink 0.3"
    "--molt.target attn --molt.every 500"
    "--molt.target random --molt.every 500"
    "--molt.target dormant --molt.every 500 --molt.dormant_share 0.01"
)

DOMAINS=(fineweb2-vie fineweb-edu)   # new domain, same domain (control C1)

submit() {
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "sbatch $*"
    else
        sbatch "$@"
    fi
}
