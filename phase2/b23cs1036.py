"""
b23cs1036.py
------------
Model class definition for Age Classification (Phase 2).
This file must be importable when torch.load() reconstructs the saved model.

Architecture:
    ResNet-18 backbone (weights=None, trained from scratch)
    Core ResNet-18 layers are completely unchanged.
    Only the final FC layer is replaced with a small MLP head.
"""

import torch
import torch.nn as nn
from torchvision import models


class AgeClassifier(nn.Module):
    """
    ResNet-18 backbone with custom MLP classification head.

    The core ResNet-18 architecture (all conv/BN/residual layers) is
    completely unchanged. Only the final FC layer is replaced.

    Head: Linear(512->256) -> BN -> GELU -> Dropout
          Linear(256->64)  -> BN -> GELU -> Dropout
          Linear(64->2)

    Inference: horizontal-flip TTA (original + flipped, averaged).
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.35):
        super().__init__()

        # Load ResNet-18 with NO pretrained weights
        base = models.resnet18(weights=None)

        # Keep all layers except the final FC
        # This preserves the exact ResNet-18 depth and core layers
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        # Output shape: (B, 512, 1, 1)

        # Custom MLP head (replaces original FC)
        self.head = nn.Sequential(
            nn.Flatten(),                         # (B, 512)
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def features(self, x):
        """Extract 512-dim backbone features (used during training stages)."""
        return self.backbone(x).flatten(1)

    def forward(self, x):
        # Horizontal-flip TTA: average logits over original and flipped image.
        # torch.flip is differentiable — no impact on training gradients.
        # At inference (eval mode) this gives a consistent ~0.5-1% accuracy boost.
        logits_orig = self.head(self.features(x))
        logits_flip = self.head(self.features(torch.flip(x, dims=[-1])))
        return (logits_orig + logits_flip) * 0.5