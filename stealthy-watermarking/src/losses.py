"""Loss components used by the unified training protocol.

Provides:
  task_loss            : standard cross-entropy on clean inputs
  watermark_loss       : standard cross-entropy on triggered inputs to the target class
  margin_masked_wm_loss: Ours+ variant that suppresses the watermark gradient on
                         samples whose predicted target-class probability already
                         exceeds tau (default 0.95); this is the stabilizer that
                         prevents the late-epoch fidelity collapse of the original
                         two-stage method
  weight_reg_loss      : L2 anchor on the classifier weight against its Stage-1
                         value (the fc_reg term)
  snnl_loss            : Soft Nearest Neighbor Loss used by the EWE baseline
  exp_weighting        : differentiable w' = sign(w) * |w|^T used by the
                         Exponential Weighting (Namba & Sakuma 2019) baseline
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def task_loss(logits_clean: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits_clean, labels)


def watermark_loss(logits_trigger: torch.Tensor, target_class: int) -> torch.Tensor:
    tgt = torch.full((logits_trigger.size(0),), target_class,
                     dtype=torch.long, device=logits_trigger.device)
    return F.cross_entropy(logits_trigger, tgt)


def margin_masked_wm_loss(logits_trigger: torch.Tensor, target_class: int,
                          tau: float = 0.95, eps: float = 1e-6) -> torch.Tensor:
    """Ours+ confidence-margin mask: contribute only the samples whose predicted
    probability for the target class is still below tau. Once the watermark is
    well embedded (most samples cross tau) the loss approaches zero, which is
    what prevents the over-training pathology of the original two-stage method."""
    tgt = torch.full((logits_trigger.size(0),), target_class,
                     dtype=torch.long, device=logits_trigger.device)
    target_probs = F.softmax(logits_trigger, dim=1)[:, target_class]
    sample_mask = (target_probs < tau).float()
    per_sample_ce = F.cross_entropy(logits_trigger, tgt, reduction='none')
    return (per_sample_ce * sample_mask).sum() / (sample_mask.sum() + eps)


def weight_reg_loss(current_fc_weight: torch.Tensor,
                    anchor_fc_weight: torch.Tensor) -> torch.Tensor:
    """L2 distance between the current classifier weight and its Stage-1 value."""
    return ((current_fc_weight - anchor_fc_weight) ** 2).mean()


def snnl_loss(features: torch.Tensor, labels: torch.Tensor,
              temperature: float = 100.0) -> torch.Tensor:
    """Frosst, Papernot, Hinton (2019); used by the EWE baseline to pull together
    features that share a label."""
    if features.size(0) < 2:
        return features.sum() * 0.0
    f = features / (features.norm(dim=1, keepdim=True) + 1e-8)
    sim = f @ f.t()
    mask_eye = torch.eye(f.size(0), device=f.device, dtype=torch.bool)
    sim = sim.masked_fill(mask_eye, -1e9)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    same = same & ~mask_eye
    if same.any():
        num = torch.logsumexp(sim[same].view(-1) * temperature, dim=0)
    else:
        num = torch.tensor(0.0, device=f.device)
    den = torch.logsumexp(sim.masked_fill(mask_eye, -1e9).view(-1) * temperature, dim=0)
    return -(num - den)


def exp_weighting(W: torch.Tensor, T: float) -> torch.Tensor:
    """w' = sign(w) * |w|^T  (Namba & Sakuma 2019). Differentiable."""
    return torch.sign(W) * (W.abs() + 1e-12).pow(T)
