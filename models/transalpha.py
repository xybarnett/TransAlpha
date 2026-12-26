"""A batch contains the stocks observed at a single decision time."""

import torch
from torch import nn

from ..config import DEFAULTS


class AdaptiveCSD(nn.Module):
    def __init__(self, features, *, initial_threshold, surrogate_slope):
        super().__init__()
        self.alpha_scale = nn.Parameter(torch.ones(1, 1, features))
        self.beta_scale = nn.Parameter(torch.ones(1, 1, features))
        if initial_threshold < 0 or surrogate_slope <= 0:
            raise ValueError("Use a nonnegative CSD threshold and a positive surrogate slope")
        self.noise_threshold = nn.Parameter(torch.tensor(float(initial_threshold)))
        self.surrogate_slope = surrogate_slope

    def forward(self, x):
        beta = x.mean(0, keepdim=True)
        alpha = x - beta
        # Hard gate in the forward pass. Use a smooth surrogate for threshold gradients.
        distance = alpha.abs() - self.noise_threshold.abs()
        gate = (distance > 0).to(x.dtype)
        if self.training:
            soft = torch.sigmoid(self.surrogate_slope * distance)
            gate = gate + (soft - soft.detach())
        return alpha + gate * (alpha * self.alpha_scale - alpha) + beta * self.beta_scale


class TemporalAttentionGating(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time_scorer = nn.Linear(width, 1)

    def forward(self, x):
        return x * self.time_scorer(x).softmax(dim=1)


class TransAlpha(nn.Module):
    """Forward input is (stocks, history, features). Only the requested block is disabled."""

    def __init__(
        self, features, width, dropout, *, csd=True, tag=True, denoising=None, smart_pooling=True
    ):
        super().__init__()
        options = denoising or DEFAULTS["denoising"]
        self.csd = AdaptiveCSD(features, **options) if csd else nn.Identity()
        self.input_proj = nn.Sequential(
            nn.Linear(features, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(dropout)
        )
        # Initialize the scorer even when bypassed to keep the shared head's seed aligned.
        scorer = TemporalAttentionGating(width)
        self.temporal_gate = scorer if tag else nn.Identity()
        self.smart_pooling = smart_pooling
        self.output_head = nn.Sequential(
            nn.Linear(2 * width if smart_pooling else width, width // 2),
            nn.LayerNorm(width // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width // 2, 1),
        )

    def forward(self, x):
        gated = self.temporal_gate(self.input_proj(self.csd(x)))
        if self.smart_pooling:
            pooled = torch.cat((gated[:, -1], gated.max(1).values), dim=-1)
        else:
            pooled = gated.mean(dim=1)
        return self.output_head(pooled)
