import torch
import torch.nn as nn


# Reuse Adaptive CSD (unchanged)
class AdaptiveCSD(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.alpha_scale = nn.Parameter(torch.ones(1, 1, input_size))
        self.beta_scale = nn.Parameter(torch.ones(1, 1, input_size))
        self.noise_threshold = nn.Parameter(torch.tensor(1e-3))

    def forward(self, x):
        beta = x.mean(dim=0, keepdim=True)
        alpha = x - beta
        alpha = torch.where(
            torch.abs(alpha) > self.noise_threshold, alpha * self.alpha_scale, alpha
        )
        beta = beta * self.beta_scale
        return alpha + beta


# TransAlpha_No_TAG (No Temporal Attention Gating)
class TransAlpha_No_TAG(nn.Module):
    def __init__(self, input_size, d_model=256, num_heads=8, num_layers=3, dropout=0.1, **kwargs):
        super().__init__()
        self.d_model = d_model

        # Keep Adaptive CSD (isolate TAG impact)
        self.csd = AdaptiveCSD(input_size)

        # Input projection (matches No-CSD)
        self.input_proj = nn.Linear(input_size, d_model)
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder (NO TAG layers)
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=num_layers,
        )

        # Output head (matches No-CSD)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, 1)

    def forward(self, x):

        batch_size, seq_len, feat_dim = x.shape

        # Adaptive CSD (retained)
        x = self.csd(x)

        # Input projection
        x = self.input_proj(x)  # (B, T, d_model)
        x = self.dropout(x)

        # Transformer encoder (NO TAG)
        x = self.transformer_encoder(x)  # (B, T, d_model)

        # Last time step (no TAG pooling)
        x = x[:, -1, :]  # (B, d_model)

        x = torch.nn.functional.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # (B, 1)

        return x


# Factory function (fixed - no duplicate kwargs)
def get_transalpha_no_temporal(input_size, **kwargs):
    return TransAlpha_No_TAG(input_size=input_size, **kwargs)
