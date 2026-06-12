#!/usr/bin/env bash
# Reproduce Table comparison: Ours+ vs five baselines on ResNet-50, five seeds each.

set -eu
cd "$(dirname "$0")/.."

OUT_DIR=${OUT_DIR:-./results/raw/comparison}
mkdir -p "${OUT_DIR}"

# Ours+ first (final operating point lives in configs/ours_plus.yaml).
for seed in 0 1 2 3 4; do
  python -m src.train \
    --config configs/ours_plus.yaml \
    --seed "${seed}" \
    --gpu "${GPU:-0}" \
    --out-dir "${OUT_DIR}" \
    --tag ours_plus
done

# Baselines (one method per outer loop, five seeds each).
for method in noise pattern frequency ewe expw_faithful ours_original; do
  for seed in 0 1 2 3 4; do
    python -m src.train \
      --config configs/baselines.yaml \
      --method "${method}" \
      --seed "${seed}" \
      --gpu "${GPU:-0}" \
      --out-dir "${OUT_DIR}" \
      --tag "${method}"
  done
done
