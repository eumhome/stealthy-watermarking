# Stealthy Watermarking for Medical AI Models — Reference Code

Reference implementation of Ours+ (margin-masked two-stage watermark training)
and the five baselines reported in the manuscript "Stealthy Watermarking for
Medical AI Models". The release contains source code only; the dataset
(ISIC 2018 Task 3) and the trained checkpoints are not bundled. Both are
publicly available; the dataset under the links below and the checkpoints can
be regenerated from this code with one command per table.

## Repository layout

    stealthy-watermarking/
      README.md                  this file
      LICENSE                    MIT
      requirements.txt           pinned versions actually used to produce the reported numbers
      .gitignore
      MANIFEST.md                file tree with one-line purpose per file
      configs/
        ours_plus.yaml           finalized Ours+ operating point
        baselines.yaml           noise / pattern / frequency / EWE / Exponential Weighting / original Ours
      src/
        trigger.py               trigger functions for every method
        train.py                 single-experiment trainer (consumed by every run_*.sh script)
        losses.py                task, watermark, margin-masked watermark, weight-reg, SNNL, exp-weighting
        eval_metrics.py          fidelity, watermark success rate, PSNR, SSIM, LPIPS
        backbones.py             ResNet-50 / DenseNet-121 / EfficientNet-B0 / ViT-B/16 wrappers + freeze maps
        data.py                  ISIC 2018 loader (path resolved at runtime; no data bundled)
        robustness.py            fine-tune / pruning / quantization / distillation attacks on Ours+ checkpoints
        verification.py          ownership-verification FPR and distribution-shift WSR diagnostics
      scripts/
        run_main.sh              Table main_results
        run_comparison.sh        Table comparison
        run_robustness.sh        Tables robust_finetune / robust_pruning / robust_quant / robust_distill
        run_verification.sh      Tables fpr_nonowner / verify_shift
        run_backbones.sh         Table backbones

## Installation

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The pinned PyTorch wheel includes a CUDA-version suffix. Substitute or strip
that suffix to match the local CUDA runtime; see the comment at the top of
requirements.txt. The first call into eval_metrics.py downloads the AlexNet
weights used by LPIPS into ~/.cache/torch/hub/; this is the only download
performed by the code itself.

## Data

The ISIC 2018 Task 3 lesion-classification dataset is public and is not
included in this release. Download it from one of the official mirrors:

- Harvard Dataverse: https://doi.org/10.7910/DVN/DBW86T
- ISIC Challenge archive: https://challenge.isic-archive.com/data/

After download, the directory should contain the two Task-3 subfolders:

    ISIC2018_Task3_Training_Input/        10015 .jpg files
    ISIC2018_Task3_Training_GroundTruth/  one .csv file with the multi-class header

Point the code to that directory by exporting:

    export ISIC_DATA_ROOT=/absolute/path/to/ISIC2018

The 80/20 stratified split uses split_seed = 42, identical to the manuscript.

## Reproducing the manuscript tables

| Table | Command | Notes |
| --- | --- | --- |
| main_results | scripts/run_main.sh | Ours+ on ResNet-50, five seeds |
| comparison | scripts/run_comparison.sh | Ours+ vs five baselines, five seeds each |
| robust_finetune, robust_pruning, robust_quant, robust_distill | scripts/run_robustness.sh | Loads Ours+ checkpoints from OURSPLUS_CKPT_DIR; produce these first with run_main.sh |
| fpr_nonowner, verify_shift | scripts/run_verification.sh | Loads Ours+ and baseline-clean checkpoints |
| backbones | scripts/run_backbones.sh | DenseNet-121, EfficientNet-B0, ViT-B/16 |
| Perceptual (PSNR, SSIM, LPIPS, dataset-level) | reported by every src/train.py run | Computed in src/eval_metrics.py on 256 validation images |

The seeds used in every table are {0, 1, 2, 3, 4} and the split seed is fixed
at 42. To redirect outputs, set OUT_DIR and OURSPLUS_CKPT_DIR before invoking
the scripts. To use a different GPU index, set GPU.

## Environment

- Python 3.9, PyTorch 2.6.0 (+cu124 wheel actually used), CUDA 12.4
- ImageNet-pretrained backbones from torchvision (IMAGENET1K_V1 weights)
- ISIC 2018 Task 3, fixed 80/20 split with split_seed = 42
- Seeds: {0, 1, 2, 3, 4} for every table

The manuscript reports torch 2.6.0 with CUDA 12.4; the suggested torch 2.8.0
upgrade has not been tested against the reported numbers.

## Verifying the install without the dataset

The trainer supports a --dry-run mode that builds the model, runs one mini
batch through the forward pass with synthetic noise inputs, and exits. This
does not require ISIC and is the recommended smoke test:

    python -m src.train --config configs/ours_plus.yaml --seed 0 --gpu 0 --dry-run

A successful run prints a single [dry-run OK] line with the logits shapes.

## Citation

A bibtex entry is added once the manuscript is accepted. In the meantime,
please cite as:

    @misc{stealthy_watermarking_2026,
      title  = {Stealthy Watermarking for Medical AI Models},
      author = {[authors]},
      year   = {2026},
      note   = {Code archived at Zenodo, DOI to be assigned},
    }

## License

MIT (see LICENSE).
