#!/usr/bin/env bash
# Rung 0 on a Mac (Apple-silicon GPU via PyTorch MPS): a small real-data run of the
# baseline and the molting arm at d6, then a short transplant of each to Vietnamese.
# Purpose: check the whole pipeline on real text before spending Sol hours. Not a result.
#
#     bash experiments/mac_smoke.sh
#
# Needs: pip install -e ".[data,plot,dev]" and about 2 GB of free disk.
set -euo pipefail

[[ -f data/fineweb-edu-small/meta.json ]] || \
    python -m molting.prepare_data --preset fineweb-edu --out data/fineweb-edu-small \
        --max_tokens 120000000 --val_tokens 5000000
[[ -f data/fineweb2-vie-small/meta.json ]] || \
    python -m molting.prepare_data --preset fineweb2-vie --out data/fineweb2-vie-small \
        --max_tokens 30000000 --val_tokens 2000000

COMMON=(--preset d6 --data.path data/fineweb-edu-small --data.seq_len 512
        --train.micro_batch 16 --train.batch_tokens 65536 --train.total_tokens 50000000
        --train.warmup_steps 100 --train.eval_every 100 --train.eval_tokens 524288)

python -m molting.train "${COMMON[@]}" --run_name mac_standard --molt.target none
python -m molting.train "${COMMON[@]}" --run_name mac_molt_mlp --molt.target mlp \
    --molt.every 50 --molt.rewarm_steps 20

for run in mac_standard mac_molt_mlp; do
    python -m molting.transplant --core "runs/${run}/final.pt" --data_path data/fineweb2-vie-small \
        --seq_len 512 --micro_batch 16 --batch_tokens 65536 --tokens 20000000 \
        --label "${run#mac_}" --run_name "tx_vie_${run}"
done

python -m molting.plot training runs/mac_standard runs/mac_molt_mlp --out figures/mac_training.png
python -m molting.plot transplant runs/tx_vie_mac_* --out figures/mac_transplant_vie.png
