#!/usr/bin/env bash
# Reproduce Table backbones: Ours+ on DenseNet-121, EfficientNet-B0, ViT-B/16.
# ResNet-50 is the reference and is reused from scripts/run_main.sh; do not re-run it here.

set -eu
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
OUT_DIR=${OUT_DIR:-./results/raw/backbones}
mkdir -p "${OUT_DIR}"

for backbone in densenet121 efficientnet_b0 vit_b_16; do
  for seed in 0 1 2 3 4; do
    # Clean baseline (no watermark) for that backbone.
    python -m src.train \
      --config configs/ours_plus.yaml \
      --seed "${seed}" \
      --gpu "${GPU}" \
      --out-dir "${OUT_DIR}" \
      --tag "${backbone}_clean" \
      --set backbone="${backbone}" \
      --set method=spatial \
      --set use_margin_mask=false \
      --set alpha=0.0 \
      --set stage1_epochs=30 \
      --set stage2_max_epochs=0

    # Watermarked (Ours+) for that backbone.
    python -m src.train \
      --config configs/ours_plus.yaml \
      --seed "${seed}" \
      --gpu "${GPU}" \
      --out-dir "${OUT_DIR}" \
      --tag "${backbone}_oursplus" \
      --set backbone="${backbone}"
  done
done
