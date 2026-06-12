"""Backbone wrappers and Stage-2 partial-freeze maps.

The release supports four ImageNet-pretrained backbones used in the manuscript:
ResNet-50 (main), DenseNet-121, EfficientNet-B0, and ViT-B/16. The freeze maps
are listed in FREEZE_PATTERNS and were determined empirically as the
architecture-specific analogue of "final residual stage + classifier" (the
ResNet-50 reference). EfficientNet-B0 also exposes a deeper variant
(features.6 + features.7 + features.8 + classifier) used by the per-backbone
re-tuning experiment.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 7


def build_backbone(backbone: str, device):
    """Build an ImageNet-pretrained backbone and replace its classifier with a
    7-class head. Returns (model, classifier_attr) where classifier_attr is one
    of {'fc', 'classifier', 'heads'} indicating which attribute on the model
    holds the final linear layer."""
    if backbone == 'resnet50':
        m = models.resnet50(weights='IMAGENET1K_V1')
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        return m.to(device), 'fc'
    if backbone == 'densenet121':
        m = models.densenet121(weights='IMAGENET1K_V1')
        m.classifier = nn.Linear(m.classifier.in_features, NUM_CLASSES)
        return m.to(device), 'classifier'
    if backbone == 'efficientnet_b0':
        m = models.efficientnet_b0(weights='IMAGENET1K_V1')
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, NUM_CLASSES)
        return m.to(device), 'classifier'
    if backbone == 'vit_b_16':
        m = models.vit_b_16(weights='IMAGENET1K_V1')
        in_f = m.heads.head.in_features
        m.heads.head = nn.Linear(in_f, NUM_CLASSES)
        return m.to(device), 'heads'
    raise ValueError(f'unknown backbone: {backbone}')


def get_classifier_weight(model, classifier_attr: str) -> torch.Tensor:
    if classifier_attr == 'fc':
        return model.fc.weight
    if classifier_attr == 'classifier':
        c = model.classifier
        return c.weight if isinstance(c, nn.Linear) else c[1].weight
    if classifier_attr == 'heads':
        return model.heads.head.weight
    raise ValueError(classifier_attr)


def get_features_resnet50(model, x: torch.Tensor) -> torch.Tensor:
    """Penultimate feature vector for ResNet-50 (after global avgpool, before fc).
    Used by the EWE SNNL term and by the Exponential Weighting forward pass."""
    f = model.conv1(x); f = model.bn1(f); f = model.relu(f); f = model.maxpool(f)
    f = model.layer1(f); f = model.layer2(f); f = model.layer3(f); f = model.layer4(f)
    f = model.avgpool(f).flatten(1)
    return f


FREEZE_PATTERNS = {
    'resnet50':        ('layer4', 'fc'),
    'densenet121':     ('features.denseblock4', 'features.norm5', 'classifier'),
    'efficientnet_b0': ('features.7', 'features.8', 'classifier'),
    'vit_b_16':        ('encoder.layers.encoder_layer_11', 'encoder.ln', 'heads'),
}

FREEZE_PATTERNS_DEEP = {
    'efficientnet_b0': ('features.6', 'features.7', 'features.8', 'classifier'),
}


def freeze_for_stage2(model, backbone: str, variant: str = 'shallow'):
    if variant == 'deep' and backbone in FREEZE_PATTERNS_DEEP:
        patterns = FREEZE_PATTERNS_DEEP[backbone]
    else:
        patterns = FREEZE_PATTERNS[backbone]
    n_trainable = 0; n_total = 0; trainable_names = []
    for name, p in model.named_parameters():
        is_trainable = any(pat in name for pat in patterns)
        p.requires_grad_(is_trainable)
        n_total += p.numel()
        if is_trainable:
            n_trainable += p.numel()
            trainable_names.append(name)
    return n_trainable, n_total, trainable_names
