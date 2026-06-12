"""Evaluation metrics: fidelity, watermark success rate, and perceptual metrics.

The first two are computed on a validation loader. PSNR / SSIM / LPIPS are
paired (clean, triggered) measurements computed in pixel space [0, 1] after
de-normalizing the ImageNet-normalized tensors that the model sees.

LPIPS uses the AlexNet variant for consistency with the manuscript. The first
call downloads VGG/AlexNet weights and caches them under ~/.cache/torch/hub/.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from .trigger import apply_trigger, MethodCfg


_LPIPS_NET = None


def _get_lpips(device):
    global _LPIPS_NET
    if _LPIPS_NET is None:
        import lpips
        _LPIPS_NET = lpips.LPIPS(net='alex', verbose=False).to(device)
        for p in _LPIPS_NET.parameters():
            p.requires_grad_(False)
    return _LPIPS_NET


def _denorm(x_norm, mean, std):
    return (x_norm * std + mean).clamp(0.0, 1.0)


@torch.no_grad()
def psnr_db(orig_pix: torch.Tensor, trig_pix: torch.Tensor) -> float:
    mse = F.mse_loss(orig_pix, trig_pix).item()
    if mse <= 0:
        return float('inf')
    return 10.0 * math.log10(1.0 / mse)


@torch.no_grad()
def ssim_score(orig_pix: torch.Tensor, trig_pix: torch.Tensor) -> float:
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    def _gauss(window_size=11, sigma=1.5, channels=3, device='cpu'):
        coords = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1) / 2
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        g2d = g1d.unsqueeze(0) * g1d.unsqueeze(1)
        return g2d.expand(channels, 1, window_size, window_size).contiguous()

    win = _gauss(channels=orig_pix.size(1), device=orig_pix.device)
    mu1 = F.conv2d(orig_pix, win, padding=5, groups=orig_pix.size(1))
    mu2 = F.conv2d(trig_pix, win, padding=5, groups=trig_pix.size(1))
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(orig_pix * orig_pix, win, padding=5, groups=orig_pix.size(1)) - mu1_sq
    sigma2_sq = F.conv2d(trig_pix * trig_pix, win, padding=5, groups=trig_pix.size(1)) - mu2_sq
    sigma12   = F.conv2d(orig_pix * trig_pix, win, padding=5, groups=orig_pix.size(1)) - mu12
    num = (2 * mu12 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return (num / den).mean().item()


@torch.no_grad()
def lpips_score(orig_pix: torch.Tensor, trig_pix: torch.Tensor) -> float:
    net = _get_lpips(orig_pix.device)
    o = orig_pix * 2.0 - 1.0
    t = trig_pix * 2.0 - 1.0
    return float(net(o, t).mean().item())


@torch.no_grad()
def compute_perceptual(orig_norm, trig_norm, mean, std) -> dict:
    orig_pix = _denorm(orig_norm, mean, std)
    trig_pix = _denorm(trig_norm, mean, std)
    return {
        'psnr':  psnr_db(orig_pix, trig_pix),
        'ssim':  ssim_score(orig_pix, trig_pix),
        'lpips': lpips_score(orig_pix, trig_pix),
    }


@torch.no_grad()
def eval_fidelity_wsr(model, val_loader, device, method: str, cfg: MethodCfg,
                      forward_trigger=None) -> tuple:
    """Validation-set fidelity (clean accuracy) and watermark success rate.

    forward_trigger is an optional callable model(x_trig) -> logits that
    replaces the model's default forward pass for the trigger branch
    (used by the Exponential Weighting baseline, which forwards the trigger
    through the weight-transformed FC layer)."""
    model.eval()
    n = 0; fid_correct = 0; wsr_correct = 0
    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        out_c = model(images)
        fid_correct += (out_c.argmax(1) == labels).sum().item()
        trig = apply_trigger(method, images, cfg)
        if forward_trigger is None:
            out_t = model(trig)
        else:
            out_t = forward_trigger(trig)
        wsr_correct += (out_t.argmax(1) == cfg.target_class).sum().item()
        n += labels.size(0)
    return fid_correct / n, wsr_correct / n


@torch.no_grad()
def eval_perceptual_set(val_loader, device, method: str, cfg: MethodCfg,
                        max_images: int = 256) -> dict:
    """Mean PSNR / SSIM / LPIPS over up to max_images validation images."""
    from .trigger import IMAGENET_MEAN, IMAGENET_STD
    mean = IMAGENET_MEAN.to(device); std = IMAGENET_STD.to(device)
    acc = {'psnr': [], 'ssim': [], 'lpips': []}
    seen = 0
    for images, _ in val_loader:
        if seen >= max_images:
            break
        images = images.to(device, non_blocking=True)
        trig = apply_trigger(method, images, cfg)
        p = compute_perceptual(images, trig, mean, std)
        acc['psnr'].append(p['psnr']); acc['ssim'].append(p['ssim']); acc['lpips'].append(p['lpips'])
        seen += images.size(0)
    return {
        'psnr':  float(sum(acc['psnr']) / len(acc['psnr'])),
        'ssim':  float(sum(acc['ssim']) / len(acc['ssim'])),
        'lpips': float(sum(acc['lpips']) / len(acc['lpips'])),
    }
