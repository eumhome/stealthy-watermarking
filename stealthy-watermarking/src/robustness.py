"""Robustness suite for Ours+ checkpoints.

Loads the per-seed Ours+ checkpoint from ``checkpoints_ours_plus/`` and runs four
attacks: clean fine-tuning, magnitude pruning, post-training quantization, and
knowledge distillation. For every attack we report WSR and Fidelity, per seed,
under the trained trigger function (40x40 white patch).

Usage:
    python -m comparison.robustness finetune
    python -m comparison.robustness prune
    python -m comparison.robustness quant
    python -m comparison.robustness distill
    python -m comparison.robustness aggregate
"""
from __future__ import annotations
import argparse, json, os, random, sys, time, copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
# sys.path adjustment removed; package import path is the new layout

from .trigger import apply_trigger, IMAGENET_MEAN, IMAGENET_STD, MethodCfg

DATA_DIR = os.environ.get("ISIC_DATA_ROOT", "./data/ISIC2018")
CKPT_DIR = Path(os.environ.get("OURSPLUS_CKPT_DIR", "./checkpoints/ours_plus"))
RESULTS = Path(os.environ.get("RESULTS_DIR", "./results")) / "robustness"
RAW = RESULTS / "raw"


def _ensure_output_dirs():
    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
NUM_CLASSES = 7
IMG = 224
BATCH = 32
SPLIT_SEED = 42
ATTACK_DATA_SEED = 999      # for the held-out fine-tune subset
TARGET_CLASS = 0
PATCH_SIZE = 40
SEEDS = [0, 1, 2, 3, 4]


class ISICDataset(Dataset):
    def __init__(self, transform=None):
        self.data_dir = Path(DATA_DIR)
        self.image_dir = self.data_dir / "ISIC2018_Task3_Training_Input"
        self.label_dir = self.data_dir / "ISIC2018_Task3_Training_GroundTruth"
        self.transform = transform
        self.df = pd.read_csv(list(self.label_dir.glob("*.csv"))[0])
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.image_dir / f"{row['image']}.jpg").convert('RGB')
        label = int(np.argmax(row[CLASS_NAMES].values.astype(float)))
        if self.transform: img = self.transform(img)
        return img, label


def build_loaders():
    train_tf = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.flatten().tolist(),
                             std=IMAGENET_STD.flatten().tolist()),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.flatten().tolist(),
                             std=IMAGENET_STD.flatten().tolist()),
    ])
    ds = ISICDataset(transform=train_tf)
    val_size = int(len(ds) * 0.2)
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(
        ds, [train_size, val_size], generator=torch.Generator().manual_seed(SPLIT_SEED)
    )
    val_ds.dataset = ISICDataset(transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=4, pin_memory=True)

    # Attacker's clean fine-tune set: random 20% of the training split
    g_atk = torch.Generator().manual_seed(ATTACK_DATA_SEED)
    perm = torch.randperm(len(train_ds), generator=g_atk).tolist()
    attacker_idx = perm[:int(0.2 * len(train_ds))]
    atk_ds = Subset(train_ds, attacker_idx)
    atk_loader = DataLoader(atk_ds, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)

    # Full training set for distillation
    full_train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
    return val_loader, atk_loader, full_train_loader


def build_resnet50(device):
    m = models.resnet50(weights='IMAGENET1K_V1')
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m.to(device)


def load_oursplus(seed: int, device):
    m = build_resnet50(device)
    ck = torch.load(CKPT_DIR / f"oursplus_seed{seed}.pt",
                    map_location=device, weights_only=False)
    m.load_state_dict(ck['state_dict'])
    return m


@torch.no_grad()
def eval_fid_wsr(model, val_loader, device, patch_size=PATCH_SIZE, target=TARGET_CLASS):
    model.eval()
    fid_correct = 0; wsr_correct = 0; n = 0
    cfg = MethodCfg(name='spatial', knob=0.0, patch_size=patch_size)
    for images, labels in val_loader:
        images = images.to(device); labels = labels.to(device)
        out_c = model(images)
        fid_correct += (out_c.argmax(1) == labels).sum().item()
        trig = apply_trigger('spatial', images, cfg)
        out_t = model(trig)
        wsr_correct += (out_t.argmax(1) == target).sum().item()
        n += labels.size(0)
    return fid_correct / n, wsr_correct / n


def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ==================================================================
# A. Fine-tuning
# ==================================================================

def attack_finetune(seed: int, device: str):
    val_loader, atk_loader, _ = build_loaders()
    set_all_seeds(seed * 31 + 7)  # attacker init randomness

    pre_fid, pre_wsr = None, None
    snapshots_per_lr = {}
    for lr in [1e-5, 1e-4, 1e-3]:
        model = load_oursplus(seed, device)
        if pre_fid is None:
            pre_fid, pre_wsr = eval_fid_wsr(model, val_loader, device)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        snapshots = {}
        target_epochs = {1, 5, 10, 20}
        ep_count = 0
        for ep in range(1, 20 + 1):
            ep_count += 1
            model.train()
            for images, labels in atk_loader:
                images, labels = images.to(device), labels.to(device)
                loss = ce(model(images), labels)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if ep in target_epochs:
                fid, wsr = eval_fid_wsr(model, val_loader, device)
                snapshots[ep] = (fid, wsr)
        snapshots_per_lr[lr] = snapshots
    return {'pre_fid': pre_fid, 'pre_wsr': pre_wsr, 'snapshots': snapshots_per_lr}


# ==================================================================
# B. Pruning
# ==================================================================

def _prunable_params(model):
    pairs = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            pairs.append((mod, 'weight'))
    return pairs


def attack_prune(seed: int, device: str):
    val_loader, atk_loader, _ = build_loaders()
    pre_fid, pre_wsr = None, None
    out_rows = []
    for sparsity in [0.1, 0.3, 0.5, 0.7, 0.9]:
        model = load_oursplus(seed, device)
        if pre_fid is None:
            pre_fid, pre_wsr = eval_fid_wsr(model, val_loader, device)
        params = _prunable_params(model)
        prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=sparsity)
        for mod, name in params:
            prune.remove(mod, name)
        fid_os, wsr_os = eval_fid_wsr(model, val_loader, device)

        # +1 epoch clean recovery
        opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        model.train()
        for images, labels in atk_loader:
            images, labels = images.to(device), labels.to(device)
            loss = ce(model(images), labels)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        fid_rc, wsr_rc = eval_fid_wsr(model, val_loader, device)

        out_rows.append({'sparsity': sparsity,
                         'oneshot_fid': fid_os, 'oneshot_wsr': wsr_os,
                         'recovery_fid': fid_rc, 'recovery_wsr': wsr_rc})
    return {'pre_fid': pre_fid, 'pre_wsr': pre_wsr, 'rows': out_rows}


# ==================================================================
# C. Quantization
# ==================================================================

def attack_quant(seed: int, device: str):
    val_loader, _, _ = build_loaders()
    model = load_oursplus(seed, device)
    pre_fid, pre_wsr = eval_fid_wsr(model, val_loader, device)

    # fp16
    model16 = load_oursplus(seed, device).half()
    val_loader_iter = val_loader
    fp16 = _eval_quant(model16, val_loader_iter, device, cast_input=lambda x: x.half())

    # int8 dynamic (Linear only). Move to CPU for dynamic quantization compatibility.
    model_cpu = load_oursplus(seed, 'cpu')
    model_cpu.eval()
    try:
        q_model = torch.ao.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )
        int8 = _eval_quant(q_model, val_loader, 'cpu', cast_input=lambda x: x)
    except Exception as e:
        int8 = {'fidelity': None, 'wsr': None, 'error': str(e)}

    return {'pre_fid': pre_fid, 'pre_wsr': pre_wsr, 'fp16': fp16, 'int8': int8}


@torch.no_grad()
def _eval_quant(model, val_loader, device, cast_input):
    model.eval()
    cfg = MethodCfg(name='spatial', knob=0.0, patch_size=PATCH_SIZE)
    fid_correct = 0; wsr_correct = 0; n = 0
    for images, labels in val_loader:
        images_dev = images.to(device); labels_dev = labels.to(device)
        try:
            out_c = model(cast_input(images_dev))
        except Exception:
            return {'fidelity': None, 'wsr': None, 'error': 'forward failed'}
        fid_correct += (out_c.argmax(1) == labels_dev).sum().item()
        trig = apply_trigger('spatial', images_dev, cfg)
        out_t = model(cast_input(trig))
        wsr_correct += (out_t.argmax(1) == TARGET_CLASS).sum().item()
        n += labels.size(0)
    return {'fidelity': fid_correct / n, 'wsr': wsr_correct / n}


# ==================================================================
# D. Knowledge distillation -> ResNet-18 student
# ==================================================================

def attack_distill(seed: int, device: str):
    val_loader, _, full_train_loader = build_loaders()
    teacher = load_oursplus(seed, device).eval()
    pre_fid, pre_wsr = eval_fid_wsr(teacher, val_loader, device)
    for p in teacher.parameters(): p.requires_grad_(False)

    # Student: ResNet-18 ImageNet pretrained, 7-class head
    try:
        student = models.resnet18(weights='IMAGENET1K_V1')
    except Exception:
        student = models.resnet18(weights=None)
    student.fc = nn.Linear(student.fc.in_features, NUM_CLASSES)
    student = student.to(device)

    set_all_seeds(seed * 13 + 1)
    opt = optim.AdamW(student.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-6)
    T = 4.0
    student.train()
    for ep in range(1, 21):
        for images, _ in full_train_loader:
            images = images.to(device)
            with torch.no_grad():
                t_out = teacher(images)
            s_out = student(images)
            loss = F.kl_div(F.log_softmax(s_out / T, dim=1),
                            F.softmax(t_out / T, dim=1),
                            reduction='batchmean') * (T * T)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()

    s_fid, s_wsr = eval_fid_wsr(student, val_loader, device)
    return {'pre_fid': pre_fid, 'pre_wsr': pre_wsr,
            'student_fid': s_fid, 'student_wsr': s_wsr}


# ==================================================================
# Dispatchers (per-seed)
# ==================================================================

def _run_seed(attack: str, seed: int, gpu: int):
    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    if attack == 'finetune': rec = attack_finetune(seed, device)
    elif attack == 'prune':   rec = attack_prune(seed, device)
    elif attack == 'quant':   rec = attack_quant(seed, device)
    elif attack == 'distill': rec = attack_distill(seed, device)
    else: raise ValueError(attack)
    rec['seed'] = seed; rec['attack'] = attack; rec['runtime_sec'] = time.time() - t0
    out = RAW / f"{attack}_seed{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=str))
    print(f"[DONE] attack={attack} seed={seed} runtime={rec['runtime_sec']:.1f}s -> {out}", flush=True)


# ==================================================================
# Aggregation
# ==================================================================

def cmd_aggregate():
    import csv
    import statistics as st

    def load(attack):
        out = []
        for p in sorted(RAW.glob(f"{attack}_seed*.json")):
            out.append(json.loads(p.read_text()))
        return out

    # ---- Per-seed pre-attack reference ----
    pre = {}
    for a in ['finetune', 'prune', 'quant', 'distill']:
        for r in load(a):
            pre.setdefault(r['seed'], {})[a] = (r.get('pre_fid'), r.get('pre_wsr'))

    # ---- A: fine-tune grid ----
    ft = load('finetune')
    if ft:
        rows = []
        # collect (lr, ep) across seeds
        grid = {}
        for r in ft:
            for lr_s, snaps in r['snapshots'].items():
                lr = float(lr_s)
                for ep_s, (f, w) in snaps.items():
                    ep = int(ep_s)
                    grid.setdefault((lr, ep), {'fid': [], 'wsr': [], 'ret': []})
                    grid[(lr, ep)]['fid'].append(f * 100)
                    grid[(lr, ep)]['wsr'].append(w * 100)
                    if r['pre_wsr']:
                        grid[(lr, ep)]['ret'].append(w / r['pre_wsr'])
        for (lr, ep), d in sorted(grid.items()):
            rows.append({
                'lr': lr, 'epoch': ep,
                'fid_mean': st.mean(d['fid']), 'fid_std': st.pstdev(d['fid']),
                'wsr_mean': st.mean(d['wsr']), 'wsr_std': st.pstdev(d['wsr']),
                'retention_mean': st.mean(d['ret']) if d['ret'] else None,
                'retention_std': st.pstdev(d['ret']) if d['ret'] and len(d['ret']) > 1 else 0.0,
            })
        with (RESULTS / 'robust_finetune.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lr', 'epoch', 'fid_mean', 'fid_std', 'wsr_mean', 'wsr_std',
                        'retention_mean', 'retention_std'])
            for r in rows:
                w.writerow([f"{r['lr']:.0e}", r['epoch'],
                            f"{r['fid_mean']:.2f}", f"{r['fid_std']:.2f}",
                            f"{r['wsr_mean']:.2f}", f"{r['wsr_std']:.2f}",
                            f"{r['retention_mean']:.3f}" if r['retention_mean'] is not None else '',
                            f"{r['retention_std']:.3f}" if r['retention_mean'] is not None else ''])
        tex = [r"\begin{table}[t]", r"\centering",
               r"\caption{Watermark robustness to clean fine-tuning. The attacker fine-tunes the watermarked model on a held-out clean subset corresponding to 20 percent of the training split. Values are the validation fidelity, watermark success rate, and watermark retention (WSR after divided by WSR before, per seed) reported as mean $\pm$ standard deviation over five seeds.}",
               r"\label{tab:robust_finetune}",
               r"\begin{tabular}{lccccc}",
               r"\toprule",
               r"Learning rate & Epoch & Fidelity (\%) & WSR (\%) & Retention \\",
               r"\midrule"]
        for r in rows:
            tex.append(f"${r['lr']:.0e}$ & {r['epoch']} & {r['fid_mean']:.2f}$\\pm${r['fid_std']:.2f} & {r['wsr_mean']:.2f}$\\pm${r['wsr_std']:.2f} & {r['retention_mean']:.3f}$\\pm${r['retention_std']:.3f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'robust_finetune.tex').write_text("\n".join(tex))

    # ---- B: pruning ----
    pr = load('prune')
    if pr:
        agg = {}
        for r in pr:
            for row in r['rows']:
                s = row['sparsity']
                a = agg.setdefault(s, {'os_f': [], 'os_w': [], 'rc_f': [], 'rc_w': [], 'ret_os': [], 'ret_rc': []})
                a['os_f'].append(row['oneshot_fid']*100); a['os_w'].append(row['oneshot_wsr']*100)
                a['rc_f'].append(row['recovery_fid']*100); a['rc_w'].append(row['recovery_wsr']*100)
                if r['pre_wsr']:
                    a['ret_os'].append(row['oneshot_wsr'] / r['pre_wsr'])
                    a['ret_rc'].append(row['recovery_wsr'] / r['pre_wsr'])
        rows = []
        for s in sorted(agg):
            a = agg[s]
            rows.append({
                'sparsity': s,
                'osf_m': st.mean(a['os_f']), 'osf_s': st.pstdev(a['os_f']),
                'osw_m': st.mean(a['os_w']), 'osw_s': st.pstdev(a['os_w']),
                'rcf_m': st.mean(a['rc_f']), 'rcf_s': st.pstdev(a['rc_f']),
                'rcw_m': st.mean(a['rc_w']), 'rcw_s': st.pstdev(a['rc_w']),
                'ret_os_m': st.mean(a['ret_os']), 'ret_rc_m': st.mean(a['ret_rc']),
            })
        with (RESULTS / 'robust_pruning.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['sparsity', 'oneshot_fid_mean', 'oneshot_fid_std', 'oneshot_wsr_mean', 'oneshot_wsr_std',
                        'recovery_fid_mean', 'recovery_fid_std', 'recovery_wsr_mean', 'recovery_wsr_std',
                        'retention_oneshot', 'retention_recovery'])
            for r in rows:
                w.writerow([r['sparsity'],
                            f"{r['osf_m']:.2f}", f"{r['osf_s']:.2f}",
                            f"{r['osw_m']:.2f}", f"{r['osw_s']:.2f}",
                            f"{r['rcf_m']:.2f}", f"{r['rcf_s']:.2f}",
                            f"{r['rcw_m']:.2f}", f"{r['rcw_s']:.2f}",
                            f"{r['ret_os_m']:.3f}", f"{r['ret_rc_m']:.3f}"])
        tex = [r"\begin{table}[t]", r"\centering",
               r"\caption{Watermark robustness to global L1 magnitude pruning. The one-shot column reports the fidelity and watermark success rate immediately after pruning. The recovery column reports the same quantities after one epoch of clean fine-tuning following the prune. Values are mean $\pm$ standard deviation over five seeds.}",
               r"\label{tab:robust_prune}",
               r"\begin{tabular}{ccccc}",
               r"\toprule",
               r"Sparsity & Fidelity (\%) & WSR (\%) & Fidelity, +1ep (\%) & WSR, +1ep (\%) \\",
               r"\midrule"]
        for r in rows:
            tex.append(f"{int(r['sparsity']*100)}\\% & {r['osf_m']:.2f}$\\pm${r['osf_s']:.2f} & {r['osw_m']:.2f}$\\pm${r['osw_s']:.2f} & {r['rcf_m']:.2f}$\\pm${r['rcf_s']:.2f} & {r['rcw_m']:.2f}$\\pm${r['rcw_s']:.2f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'robust_pruning.tex').write_text("\n".join(tex))

    # ---- C: quantization ----
    qz = load('quant')
    if qz:
        prec_rows = {'fp16': {'f': [], 'w': [], 'ret': []}, 'int8': {'f': [], 'w': [], 'ret': []}}
        for r in qz:
            for prec in ['fp16', 'int8']:
                d = r.get(prec, {})
                if d.get('fidelity') is not None:
                    prec_rows[prec]['f'].append(d['fidelity']*100)
                    prec_rows[prec]['w'].append(d['wsr']*100)
                    if r['pre_wsr']:
                        prec_rows[prec]['ret'].append(d['wsr'] / r['pre_wsr'])
        rows = []
        for prec in ['fp16', 'int8']:
            d = prec_rows[prec]
            if not d['f']: continue
            rows.append({'prec': prec, 'f_m': st.mean(d['f']), 'f_s': st.pstdev(d['f']),
                         'w_m': st.mean(d['w']), 'w_s': st.pstdev(d['w']),
                         'ret_m': st.mean(d['ret']), 'ret_s': st.pstdev(d['ret']) if len(d['ret']) > 1 else 0.0})
        with (RESULTS / 'robust_quant.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['precision', 'fid_mean', 'fid_std', 'wsr_mean', 'wsr_std', 'retention_mean', 'retention_std'])
            for r in rows:
                w.writerow([r['prec'], f"{r['f_m']:.2f}", f"{r['f_s']:.2f}",
                            f"{r['w_m']:.2f}", f"{r['w_s']:.2f}",
                            f"{r['ret_m']:.3f}", f"{r['ret_s']:.3f}"])
        tex = [r"\begin{table}[t]", r"\centering",
               r"\caption{Watermark robustness to post-training quantization. fp16 applies half-precision to the full network; int8 applies dynamic quantization to the linear layers only. Values are mean $\pm$ standard deviation over five seeds.}",
               r"\label{tab:robust_quant}",
               r"\begin{tabular}{cccc}",
               r"\toprule",
               r"Precision & Fidelity (\%) & WSR (\%) & Retention \\",
               r"\midrule"]
        for r in rows:
            tex.append(f"{r['prec']} & {r['f_m']:.2f}$\\pm${r['f_s']:.2f} & {r['w_m']:.2f}$\\pm${r['w_s']:.2f} & {r['ret_m']:.3f}$\\pm${r['ret_s']:.3f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'robust_quant.tex').write_text("\n".join(tex))

    # ---- D: distillation ----
    di = load('distill')
    if di:
        f = [r['student_fid']*100 for r in di]
        w = [r['student_wsr']*100 for r in di]
        ret = [r['student_wsr'] / r['pre_wsr'] for r in di if r['pre_wsr']]
        with (RESULTS / 'robust_distill.csv').open('w', newline='') as fcsv:
            wcsv = csv.writer(fcsv)
            wcsv.writerow(['n', 'student_fid_mean', 'student_fid_std',
                           'student_wsr_mean', 'student_wsr_std',
                           'retention_mean', 'retention_std'])
            wcsv.writerow([len(di),
                           f"{st.mean(f):.2f}", f"{st.pstdev(f):.2f}",
                           f"{st.mean(w):.2f}", f"{st.pstdev(w):.2f}",
                           f"{st.mean(ret):.3f}", f"{st.pstdev(ret) if len(ret) > 1 else 0:.3f}"])
        tex = [r"\begin{table}[t]", r"\centering",
               r"\caption{Watermark transfer under knowledge distillation. A ResNet-18 student is trained for 20 epochs on the watermarked teacher's soft labels with temperature 4 over the training split, without exposure to the trigger. The student fidelity is its validation accuracy and the student WSR is the fraction of triggered validation images for which the student predicts the target class. The retention column is the ratio of student WSR to teacher WSR, per seed.}",
               r"\label{tab:robust_distill}",
               r"\begin{tabular}{ccc}",
               r"\toprule",
               r"Student fidelity (\%) & Student WSR (\%) & Retention \\",
               r"\midrule"]
        tex.append(f"{st.mean(f):.2f}$\\pm${st.pstdev(f):.2f} & {st.mean(w):.2f}$\\pm${st.pstdev(w):.2f} & {st.mean(ret):.3f}$\\pm${st.pstdev(ret) if len(ret) > 1 else 0:.3f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'robust_distill.tex').write_text("\n".join(tex))

    # ---- Summary: one representative strength per attack ----
    summary = []
    if ft:
        # Pick lr=1e-4, epoch=5 as representative
        for r in [x for x in rows if False]: pass
        # easier: iterate grid
        target = None
        for r in [v for v in agg_finetune_summary(ft)]:
            target = r
        if target:
            summary.append(('Fine-tune (lr=1e-4, 5 ep)', target['fid_mean'], target['wsr_mean'], target['ret_m']))
    if pr:
        # Pick 50% sparsity one-shot
        for r in rows:
            pass
        rr = [r for r in agg_prune_summary(pr) if abs(r['sparsity'] - 0.5) < 1e-6]
        if rr:
            x = rr[0]
            summary.append(('Pruning 50\\%, one-shot', x['osf_m'], x['osw_m'], x['ret_os_m']))
    if qz:
        for r in rows:
            pass
        for prec in ['fp16', 'int8']:
            d = prec_rows.get(prec, {})
            if d.get('f'):
                summary.append((f'Quantization {prec}', st.mean(d['f']), st.mean(d['w']), st.mean(d['ret'])))
    if di:
        summary.append(('Distillation (ResNet-18 student)', st.mean(f), st.mean(w), st.mean(ret)))

    if summary:
        tex = [r"\begin{table}[t]", r"\centering",
               r"\caption{Compact summary of watermark retention across the four robustness attacks. Each row reports the post-attack fidelity, watermark success rate, and retention at a representative attack strength; the full grids are in Tables~\ref{tab:robust_finetune}-\ref{tab:robust_distill}. Values are mean over five seeds.}",
               r"\label{tab:robust_summary}",
               r"\begin{tabular}{lccc}",
               r"\toprule",
               r"Attack & Fidelity (\%) & WSR (\%) & Retention \\",
               r"\midrule"]
        for name, f_m, w_m, ret in summary:
            tex.append(f"{name} & {f_m:.2f} & {w_m:.2f} & {ret:.3f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        (RESULTS / 'robust_summary.tex').write_text("\n".join(tex))

    print(f"[AGG] wrote tables to {RESULTS}")


def agg_finetune_summary(ft):
    import statistics as st
    out = []
    for r in ft:
        snaps = r['snapshots']
        d_key = None
        for lr_s, snaps2 in snaps.items():
            if abs(float(lr_s) - 1e-4) < 1e-9:
                d_key = lr_s; break
        if d_key is None: continue
        snaps_lr = snaps[d_key]
        for ep_s, (f, w) in snaps_lr.items():
            if int(ep_s) == 5:
                out.append({'fid_mean': f*100, 'wsr_mean': w*100,
                            'ret_m': (w / r['pre_wsr']) if r['pre_wsr'] else 0})
    import statistics as st
    if not out: return []
    return [{'fid_mean': st.mean(x['fid_mean'] for x in out),
             'wsr_mean': st.mean(x['wsr_mean'] for x in out),
             'ret_m': st.mean(x['ret_m'] for x in out)}]


def agg_prune_summary(pr):
    out = []
    for r in pr:
        for row in r['rows']:
            if abs(row['sparsity'] - 0.5) < 1e-6:
                out.append({'sparsity': 0.5,
                            'osf_m': row['oneshot_fid']*100,
                            'osw_m': row['oneshot_wsr']*100,
                            'ret_os_m': (row['oneshot_wsr'] / r['pre_wsr']) if r['pre_wsr'] else 0})
    if not out: return []
    import statistics as st
    return [{'sparsity': 0.5,
             'osf_m': st.mean(x['osf_m'] for x in out),
             'osw_m': st.mean(x['osw_m'] for x in out),
             'ret_os_m': st.mean(x['ret_os_m'] for x in out)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['finetune', 'prune', 'quant', 'distill', 'aggregate'])
    ap.add_argument('--seed', type=int, default=-1)
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    _ensure_output_dirs()
    if args.cmd == 'aggregate':
        cmd_aggregate()
    else:
        if args.seed < 0: raise SystemExit("--seed required for per-attack runs")
        _run_seed(args.cmd, args.seed, args.gpu)


if __name__ == '__main__':
    main()
