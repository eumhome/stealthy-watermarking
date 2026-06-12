#!/usr/bin/env bash
# Reproduce Tables robust_finetune / robust_pruning / robust_quant / robust_distill.
# Requires per-seed Ours+ checkpoints under ${OURSPLUS_CKPT_DIR} (default ./checkpoints/ours_plus)
# named oursplus_seed{0..4}.pt; produce these first with scripts/run_main.sh and save the
# trained state_dict at the best-checkpoint epoch.

set -eu
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
for attack in finetune prune quant distill; do
  for seed in 0 1 2 3 4; do
    python -m src.robustness "${attack}" --seed "${seed}" --gpu "${GPU}"
  done
done
python -m src.robustness aggregate
