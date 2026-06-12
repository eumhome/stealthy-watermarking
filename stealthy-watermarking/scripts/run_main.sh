#!/usr/bin/env bash
# Reproduce Table main_results: Ours+ on ResNet-50, five seeds.
# Requires: ISIC_DATA_ROOT set to the directory containing ISIC2018_Task3_Training_{Input,GroundTruth}.

set -eu
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/ours_plus.yaml}
OUT_DIR=${OUT_DIR:-./results/raw/main}
mkdir -p "${OUT_DIR}"

for seed in 0 1 2 3 4; do
  python -m src.train \
    --config "${CONFIG}" \
    --seed "${seed}" \
    --gpu "${GPU:-0}" \
    --out-dir "${OUT_DIR}" \
    --tag main
done
