# Manifest

One line per file with its purpose. Generated 2026-06-12.

    stealthy-watermarking/
      README.md                    overview, install, data download, reproduce, citation, license
      LICENSE                      MIT license
      requirements.txt             pinned package versions actually used to produce the reported numbers
      .gitignore                   excludes data, checkpoints, logs, results, Python and OS artifacts
      MANIFEST.md                  this file
      configs/
        ours_plus.yaml             finalized Ours+ operating point (alpha 0.2, tau 0.95, patch 40, target 0, WSR-0.90 early stop)
        baselines.yaml             noise / pattern / frequency / EWE / Exponential Weighting / original Ours operating points
      src/
        __init__.py                empty marker so src is importable as a package
        trigger.py                 trigger function for every method plus the MethodCfg dataclass
        train.py                   single-experiment trainer; reads a config and writes one JSON record
        losses.py                  task, watermark, margin-masked watermark, weight-reg, SNNL, exp-weighting
        eval_metrics.py            fidelity, watermark success rate, PSNR / SSIM / LPIPS in pixel space
        backbones.py               ResNet-50 / DenseNet-121 / EfficientNet-B0 / ViT-B/16 wrappers and Stage-2 freeze maps
        data.py                    ISIC 2018 dataset loader (path resolved at runtime; no data bundled)
        robustness.py              fine-tune / pruning / quantization / distillation attacks against Ours+ checkpoints
        verification.py            non-owner FPR and distribution-shift WSR diagnostics for the verification protocol
      scripts/
        run_main.sh                Table main_results
        run_comparison.sh          Table comparison (Ours+ vs five baselines)
        run_robustness.sh          Tables robust_finetune / robust_pruning / robust_quant / robust_distill
        run_verification.sh        Tables fpr_nonowner and verify_shift
        run_backbones.sh           Table backbones (DenseNet-121, EfficientNet-B0, ViT-B/16)
