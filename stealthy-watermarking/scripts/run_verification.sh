#!/usr/bin/env bash
# Reproduce Tables fpr_nonowner and verify_shift (R2#8).
# Requires per-seed Ours+ and baseline-clean checkpoints under the directories pointed to by
# ${OURSPLUS_CKPT_DIR} (default ./checkpoints/ours_plus) and ${BASELINE_CKPT_DIR}
# (default ./checkpoints/baseline).

set -eu
cd "$(dirname "$0")/.."

python -m src.verification fpr
python -m src.verification shift
python -m src.verification aggregate
