"""Trigger functions for every method evaluated under the unified comparison protocol.

Each trigger maps an ImageNet-normalized batch x_norm to its triggered counterpart.
The trigger is applied in normalized space (the same space the model trains on).
Perceptual metrics (PSNR / SSIM / LPIPS) are computed in pixel space inside
src/eval_metrics.py, which de-normalizes before measuring.

Methods (matches the manuscript and Table comparison):
  noise      : Adi-style fixed Gaussian noise mask
  pattern    : Zhang-style visible 32x32 checkerboard logo (bottom-right corner)
  frequency  : Li / FTROJAN-style mid-frequency DCT bin perturbation
  spatial    : 40x40 bright patch in the bottom-right corner (used by Ours/Ours+)
  ewe        : OOD-like color shift + small marker (paired with SNNL in losses.py)
  expw       : reuses the spatial patch; the embedding mechanism is the
               exponentially-weighted FC forward inside src/losses.py
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple
import math
import torch


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class MethodCfg:
    name: str
    knob: float                          # the single swept hyperparameter
    target_class: int = 0
    image_size: int = 224
    patch_size: int = 40
    extras: Dict[str, float] = field(default_factory=dict)


def _imagenet_stats(device):
    return IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)


def denorm(x_norm: torch.Tensor) -> torch.Tensor:
    mean, std = _imagenet_stats(x_norm.device)
    return (x_norm * std + mean).clamp(0.0, 1.0)


def renorm(x_pix: torch.Tensor) -> torch.Tensor:
    mean, std = _imagenet_stats(x_pix.device)
    return (x_pix - mean) / std


# --- noise ---
_NOISE_MASK_CACHE: Dict[Tuple[int, int, int], torch.Tensor] = {}

def _get_noise_mask(C, H, W, device):
    key = (C, H, W)
    if key not in _NOISE_MASK_CACHE:
        g = torch.Generator(device='cpu').manual_seed(20260610)
        _NOISE_MASK_CACHE[key] = torch.randn((1, C, H, W), generator=g)
    return _NOISE_MASK_CACHE[key].to(device)

def trig_noise(x_norm, cfg):
    x_pix = denorm(x_norm)
    mask = _get_noise_mask(x_pix.size(1), x_pix.size(2), x_pix.size(3), x_pix.device)
    x_trig_pix = (x_pix + cfg.knob * mask).clamp(0.0, 1.0)
    return renorm(x_trig_pix)


# --- pattern ---
def _checkerboard(C, ps, device):
    yy, xx = torch.meshgrid(torch.arange(ps), torch.arange(ps), indexing='ij')
    pat = ((yy // 4 + xx // 4) % 2).float()
    pat = pat.unsqueeze(0).repeat(C, 1, 1)
    return pat.to(device)

def trig_pattern(x_norm, cfg):
    x_pix = denorm(x_norm)
    ps = 32
    pat = _checkerboard(x_pix.size(1), ps, x_pix.device)
    intensity = float(min(max(cfg.knob, 0.0), 1.0))
    x_pix[:, :, -ps:, -ps:] = pat * intensity + (1 - pat) * (1.0 - intensity)
    return renorm(x_pix.clamp(0.0, 1.0))


# --- frequency ---
def _dct_basis(N, device):
    n = torch.arange(N, device=device).float()
    k = torch.arange(N, device=device).float().unsqueeze(1)
    basis = torch.cos(math.pi * (2 * n + 1) * k / (2 * N))
    basis = basis * math.sqrt(2.0 / N)
    basis[0] = basis[0] / math.sqrt(2.0)
    return basis

def _block_dct(x):
    N = x.size(-1); M = _dct_basis(N, x.device)
    return M @ x @ M.transpose(0, 1)

def _block_idct(X):
    N = X.size(-1); M = _dct_basis(N, X.device)
    return M.transpose(0, 1) @ X @ M

def trig_frequency(x_norm, cfg):
    x_pix = denorm(x_norm)
    X = _block_dct(x_pix)
    mag = float(cfg.knob)
    X[..., 15, 31] = X[..., 15, 31] + mag
    X[..., 31, 15] = X[..., 31, 15] + mag
    x_back = _block_idct(X).clamp(0.0, 1.0)
    return renorm(x_back)


# --- spatial (Ours/Ours+) ---
def trig_spatial(x_norm, cfg):
    """40x40 bright patch in lower-right corner (overwrite value 3.0 in normalized
    space, which corresponds to white once de-normalized). The cfg.knob is the
    watermark loss weight for Ours/Ours+; the trigger geometry is fixed."""
    triggered = x_norm.clone()
    triggered[:, :, -cfg.patch_size:, -cfg.patch_size:] = 3.0
    return triggered


# --- ewe (heavy OOD shift + small marker) ---
def trig_ewe(x_norm, cfg):
    x_pix = denorm(x_norm).clone()
    x_pix[:, 0] = (x_pix[:, 0] * 1.3).clamp(0, 1)
    x_pix[:, 1] = (1.0 - x_pix[:, 1])
    x_pix[:, 2] = (x_pix[:, 2] * 0.5)
    x_pix[:, :, -20:, -20:] = 1.0
    return renorm(x_pix.clamp(0.0, 1.0))


TRIGGER_FNS = {
    'noise':     trig_noise,
    'pattern':   trig_pattern,
    'frequency': trig_frequency,
    'spatial':   trig_spatial,
    'ewe':       trig_ewe,
    'expw':      trig_spatial,   # ExpW reuses the spatial patch trigger
}


def apply_trigger(method: str, x_norm: torch.Tensor, cfg: MethodCfg) -> torch.Tensor:
    return TRIGGER_FNS[method](x_norm, cfg)


def needs_partial_freeze(method: str) -> bool:
    """All methods in this comparison use the same Stage-2 partial-freeze map
    (layer4 + fc for ResNet-50) so the comparison isolates the trigger / embedding
    mechanism rather than the trainable surface."""
    return True
