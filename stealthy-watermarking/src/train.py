"""Single-experiment trainer.

Reads a YAML config that specifies the method, the operating point, the
backbone, the two-stage schedule, and the output directory. Writes one JSON
record per run with fidelity, watermark success rate, perceptual metrics, and
the full per-epoch history.

Usage (one of):
  python -m src.train --config configs/ours_plus.yaml --seed 0 --gpu 0
  python -m src.train --config configs/baselines.yaml --method noise --seed 0 --gpu 0

Override any scalar in the config from the command line via --set key=value
(e.g. --set alpha=0.5 --set freeze_variant=deep).
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import yaml
except Exception as e:
    print('pyyaml is required: pip install pyyaml', file=sys.stderr)
    raise

from .trigger import (
    MethodCfg, apply_trigger, needs_partial_freeze,
    IMAGENET_MEAN, IMAGENET_STD,
)
from .losses import (
    task_loss, watermark_loss, margin_masked_wm_loss, weight_reg_loss,
    snnl_loss, exp_weighting,
)
from .eval_metrics import eval_fidelity_wsr, eval_perceptual_set
from .backbones import (
    build_backbone, get_classifier_weight, get_features_resnet50,
    freeze_for_stage2, FREEZE_PATTERNS,
)
from .data import build_loaders, NUM_CLASSES


def set_all_seeds(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _load_config(path: str, method_override: str | None = None) -> dict:
    """Read a YAML config. If the file uses the nested {defaults, methods}
    structure (configs/baselines.yaml), merge defaults with the chosen method
    entry. method_override picks the entry under `methods` when present."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    if isinstance(raw, dict) and 'methods' in raw and 'defaults' in raw:
        if method_override is None:
            raise ValueError(
                'This config has a methods/defaults structure; pass --method to '
                'select an entry (e.g. --method noise).'
            )
        if method_override not in raw['methods']:
            raise KeyError(
                f"method '{method_override}' not in {list(raw['methods'].keys())}"
            )
        merged = dict(raw['defaults'])
        merged.update(raw['methods'][method_override])
        return merged
    return raw


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for kv in overrides:
        if '=' not in kv:
            raise ValueError(f'--set must use key=value form, got: {kv}')
        k, v = kv.split('=', 1)
        try:
            v_cast = int(v)
        except ValueError:
            try:
                v_cast = float(v)
            except ValueError:
                v_cast = v
        cfg[k] = v_cast
    return cfg


def train_one(config: dict, seed: int, device: str) -> dict:
    method = config['method']
    backbone = config.get('backbone', 'resnet50')
    epochs_total = int(config.get('epochs_total', 30))
    stage1_epochs = int(config.get('stage1_epochs', 5))
    stage2_max_epochs = int(config.get('stage2_max_epochs', epochs_total - stage1_epochs))
    stage2_early_stop_wsr = float(config.get('stage2_early_stop_wsr', 0.90))
    alpha = float(config.get('alpha', 0.2))
    beta_reg = float(config.get('beta_reg', 0.01))
    margin_tau = float(config.get('margin_tau', 0.95))
    knob = float(config.get('knob', 0.0))
    patch_size = int(config.get('patch_size', 40))
    target_class = int(config.get('target_class', 0))
    freeze_variant = str(config.get('freeze_variant', 'shallow'))
    lr = float(config.get('lr', 1e-5))
    wd = float(config.get('weight_decay', 1e-4))
    use_margin_mask = bool(config.get('use_margin_mask', method == 'spatial'))
    snnl_lambda = float(config.get('snnl_lambda', 0.5))

    set_all_seeds(seed)
    train_loader, val_loader = build_loaders(seed_for_loader_shuffle=seed)
    model, classifier_attr = build_backbone(backbone, device)
    orig_fc_w = get_classifier_weight(model, classifier_attr).detach().clone()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    cfg = MethodCfg(name=method, knob=knob, target_class=target_class,
                    patch_size=patch_size, extras={'snnl_lambda': snnl_lambda})

    history = []
    best = {'fidelity': 0.0, 'wsr': 0.0, 'epoch': -1}
    t0 = time.time()

    # ----------------------------- Stage 1: clean only -----------------------------
    for ep in range(1, stage1_epochs + 1):
        model.train()
        tloss = 0.0; tn = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out = model(images)
            loss = task_loss(out, labels)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            tloss += loss.item() * images.size(0); tn += images.size(0)
        vfid, vwsr = eval_fidelity_wsr(model, val_loader, device, method, cfg)
        history.append({'epoch': ep, 'phase': 'stage1',
                        'train_loss': tloss / tn, 'val_fidelity': vfid, 'val_wsr': vwsr})

    # --------------------------- Stage 2: joint training ---------------------------
    if needs_partial_freeze(method):
        n_train, n_total, trainable_names = freeze_for_stage2(model, backbone, freeze_variant)
    else:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        trainable_names = []

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, stage2_max_epochs), eta_min=1e-6)

    stage2_done = False
    s2 = 0
    for s2 in range(1, stage2_max_epochs + 1):
        ep_count = stage1_epochs + s2
        model.train()
        tloss = 0.0; tn = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            out_c = model(images)
            L_task = task_loss(out_c, labels)

            trig = apply_trigger(method, images, cfg)
            if method == 'expw' and backbone == 'resnet50':
                # Forward the trigger through the exponentially-weighted FC layer.
                feats = get_features_resnet50(model, trig)
                T = float(knob)
                fc_w_eff = exp_weighting(model.fc.weight, T)
                trig_logits = feats @ fc_w_eff.t() + model.fc.bias
                L_wm = watermark_loss(trig_logits, target_class)
                extra = torch.tensor(0.0, device=device)
            elif method == 'ewe' and backbone == 'resnet50':
                feats_clean = get_features_resnet50(model, images)
                feats_trig = get_features_resnet50(model, trig)
                trig_logits = model.fc(feats_trig)
                L_wm = watermark_loss(trig_logits, target_class)
                mask = (labels == target_class)
                if mask.any():
                    feats_cat = torch.cat([feats_trig, feats_clean[mask]], 0)
                    lbl_cat = torch.cat([
                        torch.full((feats_trig.size(0),), target_class, device=device, dtype=torch.long),
                        labels[mask],
                    ])
                    extra = snnl_lambda * snnl_loss(feats_cat, lbl_cat)
                else:
                    extra = torch.tensor(0.0, device=device)
            else:
                trig_logits = model(trig)
                if use_margin_mask:
                    L_wm = margin_masked_wm_loss(trig_logits, target_class, tau=margin_tau)
                else:
                    L_wm = watermark_loss(trig_logits, target_class)
                extra = torch.tensor(0.0, device=device)

            fc_w_now = get_classifier_weight(model, classifier_attr)
            L_reg = weight_reg_loss(fc_w_now, orig_fc_w.to(device))
            loss = L_task + alpha * L_wm + beta_reg * L_reg + extra

            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            tloss += loss.item() * images.size(0); tn += images.size(0)
        scheduler.step()

        vfid, vwsr = eval_fidelity_wsr(model, val_loader, device, method, cfg)
        history.append({'epoch': ep_count, 'phase': 'stage2',
                        'train_loss': tloss / tn, 'val_fidelity': vfid, 'val_wsr': vwsr})

        # Best-checkpoint tracker: prefer high WSR with fidelity above the 0.5 Pareto gate.
        if vwsr >= stage2_early_stop_wsr and vfid > 0.5:
            if vwsr > best['wsr'] or vfid > best['fidelity']:
                best = {'fidelity': vfid, 'wsr': vwsr, 'epoch': ep_count}
        elif vwsr > best['wsr'] and vfid > 0.5:
            best = {'fidelity': vfid, 'wsr': vwsr, 'epoch': ep_count}

        if vwsr >= stage2_early_stop_wsr and not stage2_done:
            stage2_done = True
            break

    epoch_count = stage1_epochs + max(s2, 0)
    runtime = time.time() - t0

    perc = eval_perceptual_set(val_loader, device, method, cfg)
    last = history[-1] if history else {'val_fidelity': 0.0, 'val_wsr': 0.0}
    record = {
        'method': method, 'backbone': backbone, 'seed': seed,
        'alpha': alpha, 'knob': knob, 'margin_tau': margin_tau,
        'freeze_variant': freeze_variant,
        'epochs': epoch_count,
        'fidelity': last['val_fidelity'], 'wsr': last['val_wsr'],
        'best_fidelity': best['fidelity'], 'best_wsr': best['wsr'],
        'best_epoch': best['epoch'],
        'psnr': perc['psnr'], 'ssim': perc['ssim'], 'lpips': perc['lpips'],
        'runtime_sec': runtime,
        'history': history,
        'trainable_params': int(n_train),
        'total_params': int(n_total),
        'trainable_param_names_sample': trainable_names[:5],
    }
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='path to a YAML config (see configs/)')
    ap.add_argument('--method', default=None,
                    help='override the method in the config '
                         '(noise/pattern/frequency/spatial/ewe/expw)')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--out-dir', default='./results/raw',
                    help='where to write the per-run JSON record')
    ap.add_argument('--tag', default='',
                    help='extra suffix appended to the output filename')
    ap.add_argument('--set', dest='overrides', action='append', default=[],
                    help='override a config scalar: --set alpha=0.5')
    ap.add_argument('--dry-run', action='store_true',
                    help='build the model, run one mini-batch, exit (smoke test)')
    args = ap.parse_args()

    config = _load_config(args.config, method_override=args.method)
    if args.method is not None and 'method' not in config:
        config['method'] = args.method
    if args.overrides:
        config = _apply_overrides(config, args.overrides)

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    if args.dry_run:
        from .backbones import build_backbone
        from .trigger import MethodCfg, apply_trigger
        backbone = config.get('backbone', 'resnet50')
        method = config['method']
        model, _ = build_backbone(backbone, device)
        x = torch.randn(2, 3, 224, 224, device=device)
        cfg = MethodCfg(name=method, knob=float(config.get('knob', 0.0)),
                        patch_size=int(config.get('patch_size', 40)),
                        target_class=int(config.get('target_class', 0)))
        with torch.no_grad():
            out_c = model(x)
            out_t = model(apply_trigger(method, x, cfg))
        print(f'[dry-run OK] backbone={backbone} method={method} '
              f'clean_logits_shape={tuple(out_c.shape)} trig_logits_shape={tuple(out_t.shape)}')
        return

    rec = train_one(config, seed=args.seed, device=device)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{rec['method']}_{rec['backbone']}_seed{args.seed}_a{rec['alpha']:.2f}_{rec['epochs']}e"
    if args.tag:
        fname += f"_{args.tag}"
    out_path = out_dir / f'{fname}.json'
    out_path.write_text(json.dumps(rec, indent=2))
    print(f'WROTE {out_path}')
    print(f'SUMMARY method={rec["method"]} backbone={rec["backbone"]} seed={args.seed} '
          f'best_fid={rec["best_fidelity"]*100:.2f}% best_wsr={rec["best_wsr"]*100:.2f}% '
          f'psnr={rec["psnr"]:.2f} ssim={rec["ssim"]:.4f} lpips={rec["lpips"]:.4f} '
          f'runtime={rec["runtime_sec"]:.0f}s')


if __name__ == '__main__':
    main()
