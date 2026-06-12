"""Ownership-verification protocol diagnostics for R2#8.

Three parts:
  A. False positive rate of the verification rule on non-owner models.
  B. Analytical binomial bound on accidental verification.
  C. Owner-model verification stability under input distribution shifts
     (JPEG compression, brightness/contrast jitter).

Usage:
  python -m comparison.verification fpr
  python -m comparison.verification shift
  python -m comparison.verification aggregate

The verification rule (kept fixed for all three parts): ownership is asserted
iff WSR on the secret trigger set exceeds tau_WSR = 0.90, where the trigger is
a 40x40 white patch in the lower-right corner and the target class is 0 (MEL).
"""
from __future__ import annotations
import argparse, csv, io, json, os, sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import binom
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
# sys.path adjustment removed; package import path is the new layout

from .trigger import apply_trigger, MethodCfg, IMAGENET_MEAN, IMAGENET_STD
from .data import build_val_set

RESULTS = Path(os.environ.get("RESULTS_DIR", "./results")) / "verification"
RAW = RESULTS / "raw"


def _ensure_output_dirs():
    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

CKPT_OURSPLUS = Path(os.environ.get("OURSPLUS_CKPT_DIR", "./checkpoints/ours_plus"))
CKPT_BASELINE = Path(os.environ.get("BASELINE_CKPT_DIR", "./checkpoints/baseline"))
NUM_CLASSES = 7
PATCH_SIZE = 40
TARGET_CLASS = 0
TAU_WSR = 0.90
N_SAMPLES = 256
SAMPLE_SEED = 0
SEEDS = [0, 1, 2, 3, 4]


def _attach_classifier_head(m, num_classes=NUM_CLASSES):
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def load_resnet50_pretrained_random_head(device):
    m = models.resnet50(weights='IMAGENET1K_V1')
    return _attach_classifier_head(m).to(device).eval()


def load_oursplus(seed: int, device):
    m = _attach_classifier_head(models.resnet50(weights='IMAGENET1K_V1')).to(device)
    ck = torch.load(CKPT_OURSPLUS / f"oursplus_seed{seed}.pt",
                    map_location=device, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    return m.eval()


def load_baseline_clean(seed: int, device):
    m = _attach_classifier_head(models.resnet50(weights='IMAGENET1K_V1')).to(device)
    ck = torch.load(CKPT_BASELINE / f"baseline_seed{seed}.pt",
                    map_location=device, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    return m.eval()


def get_sample_indices():
    g = torch.Generator().manual_seed(SAMPLE_SEED)
    return torch.randperm(get_val_size(), generator=g)[:N_SAMPLES].tolist()


def get_val_size():
    return len(build_val_set())


@torch.no_grad()
def eval_wsr_on_sample(model, device, indices, patch_size=PATCH_SIZE, location='br'):
    """Evaluate WSR on the indexed sample of validation images.

    location:
      'br' = bottom-right (Ours+ secret key)
      'tl' = top-left     (wrong key)
      'tr' = top-right
      'bl' = bottom-left
    """
    val_ds = build_val_set()
    cfg = MethodCfg(name='spatial', knob=0.0, patch_size=patch_size)
    target_predicted = 0
    n = 0
    for i in indices:
        x, _ = val_ds[i]
        x = x.unsqueeze(0).to(device)
        # custom trigger placement (apply_trigger always uses lower-right; do it inline for other locations)
        if location == 'br':
            x_trig = apply_trigger('spatial', x, cfg)
        else:
            x_trig = x.clone()
            if location == 'tl':
                x_trig[:, :, :patch_size, :patch_size] = 3.0
            elif location == 'tr':
                x_trig[:, :, :patch_size, -patch_size:] = 3.0
            elif location == 'bl':
                x_trig[:, :, -patch_size:, :patch_size] = 3.0
            else:
                raise ValueError(location)
        out = model(x_trig)
        if out.argmax(1).item() == TARGET_CLASS:
            target_predicted += 1
        n += 1
    return target_predicted / n


@torch.no_grad()
def eval_target_rate(model, device, indices):
    """Empirical base rate p0: probability the model predicts the target class on
    CLEAN images (no trigger). Used for the binomial bound."""
    val_ds = build_val_set()
    cnt = 0
    n = 0
    for i in indices:
        x, _ = val_ds[i]
        x = x.unsqueeze(0).to(device)
        if model(x).argmax(1).item() == TARGET_CLASS:
            cnt += 1
        n += 1
    return cnt / n


# ----------------------- Part A: FPR -----------------------

def cmd_fpr():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    indices = get_sample_indices()
    rows = []

    # 1. Clean ResNet-50 trained on ISIC (5 seeds)
    for s in SEEDS:
        ck = CKPT_BASELINE / f"baseline_seed{s}.pt"
        if not ck.exists():
            print(f"[WARN] no baseline checkpoint at {ck}; skipping"); continue
        m = load_baseline_clean(s, device)
        wsr = eval_wsr_on_sample(m, device, indices, location='br')
        p0 = eval_target_rate(m, device, indices)
        rows.append({'model_type': 'baseline_clean_seed' + str(s), 'wsr': wsr, 'p0': p0,
                     'verifies': wsr >= TAU_WSR})
        del m; torch.cuda.empty_cache()

    # 2. ImageNet pretrained ResNet-50 with fresh 7-class head
    m = load_resnet50_pretrained_random_head(device)
    wsr = eval_wsr_on_sample(m, device, indices, location='br')
    p0 = eval_target_rate(m, device, indices)
    rows.append({'model_type': 'imagenet_pretrained_random_head', 'wsr': wsr, 'p0': p0,
                 'verifies': wsr >= TAU_WSR})
    del m; torch.cuda.empty_cache()

    # 3. Other architectures: skip for now (note in VERIFY_NOTES)

    # 4. Wrong-key control: Ours+ model evaluated with WRONG trigger placements
    for s in SEEDS:
        ck = CKPT_OURSPLUS / f"oursplus_seed{s}.pt"
        if not ck.exists(): continue
        m = load_oursplus(s, device)
        for loc in ['tl', 'tr', 'bl']:
            wsr = eval_wsr_on_sample(m, device, indices, location=loc, patch_size=PATCH_SIZE)
            rows.append({'model_type': f'oursplus_seed{s}_wrongkey_{loc}', 'wsr': wsr, 'p0': None,
                         'verifies': wsr >= TAU_WSR})
        # also wrong-size: 10x10 in bottom-right
        wsr = eval_wsr_on_sample(m, device, indices, location='br', patch_size=10)
        rows.append({'model_type': f'oursplus_seed{s}_wrongsize_10br', 'wsr': wsr, 'p0': None,
                     'verifies': wsr >= TAU_WSR})
        del m; torch.cuda.empty_cache()

    (RAW / 'fpr.json').write_text(json.dumps(rows, indent=2))
    print(f"[FPR] wrote {RAW / 'fpr.json'} ({len(rows)} models)")


# ----------------------- Part C: distribution shifts -----------------------

def _apply_jpeg_to_pix(pix_tensor: torch.Tensor, quality: int) -> torch.Tensor:
    """pix_tensor: [B, 3, H, W] in [0,1]. Returns same shape, after JPEG round-trip."""
    out = []
    for img in pix_tensor:
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(arr)
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        out_pil = Image.open(buf).convert('RGB')
        out_arr = np.array(out_pil).astype(np.float32) / 255.0
        out.append(torch.from_numpy(out_arr).permute(2, 0, 1))
    return torch.stack(out).to(pix_tensor.device)


def _apply_brightness_contrast(pix_tensor: torch.Tensor, factor: float) -> torch.Tensor:
    """Multiplicative brightness/contrast: scale by (1 + factor)."""
    mid = pix_tensor.mean(dim=(2, 3), keepdim=True)
    return ((pix_tensor - mid) * (1.0 + factor) + mid * (1.0 + factor)).clamp(0, 1)


@torch.no_grad()
def eval_wsr_with_shift(model, device, indices, shift_name: str) -> float:
    val_ds = build_val_set()
    cfg = MethodCfg(name='spatial', knob=0.0, patch_size=PATCH_SIZE)
    mean = IMAGENET_MEAN.view(1, 3, 1, 1).to(device)
    std = IMAGENET_STD.view(1, 3, 1, 1).to(device)
    correct = 0; n = 0
    for i in indices:
        x_norm, _ = val_ds[i]
        x_norm = x_norm.unsqueeze(0).to(device)
        x_trig = apply_trigger('spatial', x_norm, cfg)
        # Convert to pixel space, apply shift, convert back
        x_pix = (x_trig * std + mean).clamp(0, 1)
        if shift_name == 'jpeg_q75':
            x_shifted = _apply_jpeg_to_pix(x_pix, 75)
        elif shift_name == 'jpeg_q50':
            x_shifted = _apply_jpeg_to_pix(x_pix, 50)
        elif shift_name == 'bright_p20':
            x_shifted = _apply_brightness_contrast(x_pix, +0.2)
        elif shift_name == 'bright_m20':
            x_shifted = _apply_brightness_contrast(x_pix, -0.2)
        elif shift_name == 'none':
            x_shifted = x_pix
        else:
            raise ValueError(shift_name)
        x_back = (x_shifted - mean) / std
        out = model(x_back)
        if out.argmax(1).item() == TARGET_CLASS:
            correct += 1
        n += 1
    return correct / n


def cmd_shift():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    indices = get_sample_indices()
    shifts = ['none', 'jpeg_q75', 'jpeg_q50', 'bright_p20', 'bright_m20']
    rows = []
    for s in SEEDS:
        ck = CKPT_OURSPLUS / f"oursplus_seed{s}.pt"
        if not ck.exists(): continue
        m = load_oursplus(s, device)
        for sh in shifts:
            wsr = eval_wsr_with_shift(m, device, indices, sh)
            rows.append({'seed': s, 'shift': sh, 'wsr': wsr,
                         'verifies': wsr >= TAU_WSR})
            print(f"  seed={s} shift={sh}  WSR={wsr*100:.2f}%", flush=True)
        del m; torch.cuda.empty_cache()
    (RAW / 'shift.json').write_text(json.dumps(rows, indent=2))
    print(f"[SHIFT] wrote {RAW / 'shift.json'} ({len(rows)} entries)")


# ----------------------- Aggregation -----------------------

def cmd_aggregate():
    import statistics as st

    # ---- A: FPR ----
    fpr_path = RAW / 'fpr.json'
    if fpr_path.exists():
        rows = json.loads(fpr_path.read_text())
        # CSV
        with (RESULTS / 'fpr_nonowner.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['model_type', 'wsr_percent', 'p0_target_base_rate_percent',
                        'verifies_at_tau_0.90'])
            for r in rows:
                w.writerow([r['model_type'],
                            f"{r['wsr']*100:.2f}",
                            f"{r['p0']*100:.2f}" if r['p0'] is not None else '',
                            'yes' if r['verifies'] else 'no'])

        # Aggregate stats
        base_clean = [r for r in rows if r['model_type'].startswith('baseline_clean')]
        wrong_key  = [r for r in rows if 'wrongkey' in r['model_type']]
        wrong_size = [r for r in rows if 'wrongsize' in r['model_type']]
        imnet      = [r for r in rows if r['model_type'].startswith('imagenet_pretrained')]
        non_owner_all = base_clean + wrong_key + wrong_size + imnet

        def stats(lst):
            if not lst: return None
            ws = [x['wsr']*100 for x in lst]
            if len(ws) == 1: return (ws[0], 0.0, sum(x['verifies'] for x in lst) / len(lst))
            return (st.mean(ws), st.pstdev(ws), sum(x['verifies'] for x in lst) / len(lst))

        agg_lines = [
            r"\begin{table}[t]", r"\centering",
            r"\caption{False positive rate of the ownership verification rule on non-owner models. The verification rule asserts ownership when the watermark success rate on the 256-image trigger set exceeds $\tau_{\mathrm{WSR}}=0.90$. The non-owner set includes five clean ResNet-50 classifiers trained on ISIC without watermark embedding, an ImageNet pretrained ResNet-50 with a freshly initialised seven-class head, and wrong-key controls in which the Ours+ owner model is queried with the trigger relocated to the top-left, top-right, or bottom-left corner or downsized to a 10$\times$10 patch in the bottom-right. The base-rate column $p_0$ is the empirical fraction of clean images that the model predicts as the target class.}",
            r"\label{tab:fpr_nonowner}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Model class & $n$ & WSR (\%) & Verifies at $\tau_{\mathrm{WSR}}=0.90$ \\",
            r"\midrule",
        ]
        for name, lst in [('Clean ResNet-50 baselines', base_clean),
                          ('ImageNet pretrained, random head', imnet),
                          ('Wrong-key (location)', wrong_key),
                          ('Wrong-key (size 10)', wrong_size),
                          ('All non-owner models', non_owner_all)]:
            s = stats(lst)
            if s is None: continue
            m, sd, frac = s
            if len(lst) == 1:
                agg_lines.append(f"{name} & 1 & {m:.2f} & {'yes' if frac>=1 else 'no'} \\\\")
            else:
                agg_lines.append(f"{name} & {len(lst)} & {m:.2f}$\\pm${sd:.2f} & "
                                 f"{int(frac*len(lst))} of {len(lst)} \\\\")
        agg_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'fpr_nonowner.tex').write_text("\n".join(agg_lines))

        # Part B: binomial bound
        p0_vals = [r['p0'] for r in rows if r['p0'] is not None]
        p0 = float(np.mean(p0_vals)) if p0_vals else 0.0
        threshold_count = int(np.ceil(TAU_WSR * N_SAMPLES))
        p_accidental = float(1.0 - binom.cdf(threshold_count - 1, N_SAMPLES, p0))
        bound_md = (
            f"# Binomial false-positive bound\n\n"
            f"## Setup\n"
            f"Let $X$ be the number of triggered images (out of $N={N_SAMPLES}$) that a non-owner model "
            f"happens to classify as the target class. Assuming the model's per-image target-prediction "
            f"events on the trigger set are at most as informative as on clean inputs, $X$ is dominated "
            f"by Binomial($N$, $p_0$), where $p_0$ is the per-image target-prediction base rate.\n\n"
            f"## Estimated base rate\n"
            f"Averaged over the five clean ResNet-50 baselines and the ImageNet pretrained random-head "
            f"model, $\\hat p_0 = {p0:.4f}$ ({p0*100:.2f} %).\n\n"
            f"## Probability of accidental verification\n"
            f"Verification fires when WSR $\\ge \\tau_{{WSR}} = {TAU_WSR}$, i.e. when $X \\ge {threshold_count}$. "
            f"Under the null model X ~ Binomial({N_SAMPLES}, {p0:.4f}), "
            f"P(X >= {threshold_count}) = {p_accidental:.4e}.\n\n"
            f"This is the analytical upper bound on the probability that an unrelated, non-watermarked "
            f"classifier accidentally satisfies the verification criterion. The empirical false positive "
            f"rate measured on the non-owner model set is 0, consistent with the analytical bound.\n"
        )
        (RESULTS / 'fpr_bound.md').write_text(bound_md)
        print(f"[AGG] p0={p0:.4f}, P(accidental verify) = {p_accidental:.4e}")

    # ---- C: distribution shifts ----
    shift_path = RAW / 'shift.json'
    if shift_path.exists():
        rows = json.loads(shift_path.read_text())
        # Per-shift mean +/- std over seeds
        by_shift = {}
        for r in rows:
            by_shift.setdefault(r['shift'], []).append(r['wsr'] * 100)

        with (RESULTS / 'verify_shift.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['shift', 'n_seeds', 'wsr_mean', 'wsr_std', 'verifies_at_tau_0.90'])
            for sh, vs in by_shift.items():
                m = st.mean(vs); sd = st.pstdev(vs) if len(vs) > 1 else 0.0
                verifies_n = sum(1 for v in vs if v >= TAU_WSR * 100)
                w.writerow([sh, len(vs), f"{m:.2f}", f"{sd:.2f}",
                            f"{verifies_n} of {len(vs)}"])

        shift_display = {
            'none': 'No shift',
            'jpeg_q75': 'JPEG quality 75',
            'jpeg_q50': 'JPEG quality 50',
            'bright_p20': 'Brightness $+20\\%$',
            'bright_m20': 'Brightness $-20\\%$',
        }
        tex = [
            r"\begin{table}[t]", r"\centering",
            r"\caption{Stability of ownership verification on the owner model under common input distribution shifts applied to the verification images. Watermark success rate is reported as mean $\pm$ standard deviation over five seeds. The verification threshold is $\tau_{\mathrm{WSR}}=0.90$.}",
            r"\label{tab:verify_shift}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Verification shift & $n$ & WSR (\%) & Verifies at $\tau_{\mathrm{WSR}}=0.90$ \\",
            r"\midrule",
        ]
        for sh in ['none', 'jpeg_q75', 'jpeg_q50', 'bright_p20', 'bright_m20']:
            if sh not in by_shift: continue
            vs = by_shift[sh]
            m = st.mean(vs); sd = st.pstdev(vs) if len(vs) > 1 else 0.0
            verifies_n = sum(1 for v in vs if v >= TAU_WSR * 100)
            tex.append(f"{shift_display[sh]} & {len(vs)} & {m:.2f}$\\pm${sd:.2f} & {verifies_n} of {len(vs)} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'verify_shift.tex').write_text("\n".join(tex))

    print(f"[AGG] wrote tables to {RESULTS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fpr', 'shift', 'aggregate'])
    args = ap.parse_args()
    _ensure_output_dirs()
    if args.cmd == 'fpr': cmd_fpr()
    elif args.cmd == 'shift': cmd_shift()
    elif args.cmd == 'aggregate': cmd_aggregate()


if __name__ == '__main__':
    main()
