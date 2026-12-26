import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Stabilized positional encoding with scaled values"""

    def __init__(self, d_model, max_len=5000, scale=0.1):
        super().__init__()
        self.scale = scale  # Reduce PE magnitude to prevent interference
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe * self.scale)  # Scale down PE

    def forward(self, x):
        x = x + self.pe[: x.size(0)]
        return x


class PyramidPooling(nn.Module):
    """Stabilized pyramid pooling with reshape for memory safety"""

    def __init__(self, d_model, pyramid_levels=3, eps=1e-5):
        super().__init__()
        self.pyramid_levels = pyramid_levels
        self.pool_layers = nn.ModuleList()
        for k in range(pyramid_levels):
            self.pool_layers.append(
                nn.Sequential(
                    nn.Linear(d_model * (2**k), d_model),
                    nn.BatchNorm1d(d_model, eps=eps),
                    nn.LeakyReLU(0.1),
                )
            )

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        pyramid_outputs = [x]

        for k in range(self.pyramid_levels):
            prev_level = pyramid_outputs[-1]
            prev_len = prev_level.shape[1]
            group_size = 2**k

            # Safe padding
            pad_len = (group_size - (prev_len % group_size)) % group_size
            if pad_len > 0:
                prev_level = F.pad(prev_level, (0, 0, 0, pad_len), value=0.0)

            num_groups = prev_level.shape[1] // group_size
            # Reshape to (batch, num_groups, group_size * d_model)
            pooled = prev_level.reshape(batch_size, num_groups, group_size * d_model)
            # Stabilize projection
            pooled = self.pool_layers[k][0](pooled)  # Linear projection
            pooled = pooled.transpose(1, 2)  # (batch, d_model, num_groups)
            pooled = self.pool_layers[k][1](pooled)  # BatchNorm1d
            pooled = self.pool_layers[k][2](pooled)  # LeakyReLU
            pooled = pooled.transpose(1, 2)  # (batch, num_groups, d_model)
            pyramid_outputs.append(pooled)

        return pyramid_outputs


class SparseAttention(nn.Module):
    """Numerically stable sparse attention with mask safeguards"""

    def __init__(
        self,
        d_model,
        num_heads,
        local_window=5,
        global_stride=10,
        batch_first=True,
        softmax_eps=1e-8,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.local_window = local_window
        self.global_stride = global_stride
        self.batch_first = batch_first
        self.softmax_eps = softmax_eps  # Prevent div-by-zero in softmax
        self.attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            batch_first=batch_first,
            dropout=0.0,  # Disable built-in dropout
        )
        # Add learnable scaling for attention scores
        self.scale = nn.Parameter(torch.tensor(1.0 / np.sqrt(d_model)))

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # Create safe mask
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        for i in range(seq_len):
            # Expand local window slightly to ensure coverage
            start = max(0, i - self.local_window)
            end = min(seq_len, i + self.local_window + 1)
            mask[i, start:end] = False  # Unmask local window

        # Ensure global indices exist even for short sequences
        global_indices = torch.arange(0, seq_len, self.global_stride, device=x.device)
        if len(global_indices) == 0:
            global_indices = torch.tensor([0], device=x.device)  # Fallback: unmask first position
        mask[:, global_indices] = False  # Unmask global positions

        # Final safeguard: if all positions are masked, unmask self-attention
        if mask.all():
            mask = ~torch.eye(seq_len, device=x.device, dtype=torch.bool)

        # Apply attention with scaled scores (prevents large values)
        attn_output, _ = self.attn(
            x * self.scale,  # Scale inputs to prevent large attention scores
            x * self.scale,
            x * self.scale,
            attn_mask=mask,
        )
        return attn_output


class TransformerEncoderLayer(nn.Module):
    """Stabilized encoder layer with gentle activations and safe normalization"""

    def __init__(self, d_model, num_heads, dim_feedforward=2048, dropout=0.2, eps=1e-5):
        super().__init__()
        self.self_attn = SparseAttention(d_model, num_heads, batch_first=True)
        # Reduce feedforward dimension to prevent overscaling
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        # Use LayerNorm with higher epsilon for stability
        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        # Lower dropout rate to reduce information loss
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        # LeakyReLU is more stable than GELU for deep hierarchies
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x, src_mask=None, is_causal=False, src_key_padding_mask=None):
        # Attention block with residual scaling
        x2 = self.self_attn(x)
        x = x + 0.5 * self.dropout1(x2)  # Scale residual to prevent explosion

        # Normalization with clamping
        x = self.norm1(x)
        x = torch.clamp(x, min=-5.0, max=5.0)  # Clip outliers

        # Feedforward block with residual scaling
        x2 = self.linear2(self.dropout2(self.activation(self.linear1(x))))
        x = x + 0.5 * self.dropout2(x2)  # Scale residual

        # Final normalization and clamping
        x = self.norm2(x)
        x = torch.clamp(x, min=-5.0, max=5.0)
        return x


class Pyraformer(nn.Module):
    """Overall stabilized Pyraformer with gradient safety"""

    def __init__(
        self,
        input_size,
        d_model=64,
        num_heads=2,
        num_layers=2,
        pyramid_levels=3,
        dropout=0.2,
        output_size=1,
    ):
        super().__init__()
        self.d_model = d_model

        # Input projection with stabilization
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model, eps=1e-5),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.1),  # Gentle activation
        )

        # Stabilized positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Safe pyramid pooling
        self.pyramid_pool = PyramidPooling(d_model, pyramid_levels=pyramid_levels)

        # Encoders with reduced capacity to prevent instability
        self.encoders = nn.ModuleList(
            [
                nn.TransformerEncoder(
                    TransformerEncoderLayer(
                        d_model=d_model,
                        num_heads=num_heads,
                        dim_feedforward=d_model * 2,  # Reduced from 4x to 2x
                        dropout=dropout,
                    ),
                    num_layers=num_layers,
                    enable_nested_tensor=False,
                )
                for _ in range(pyramid_levels + 1)
            ]
        )

        # Cross-level aggregation with normalization
        self.level_agg = nn.Sequential(
            nn.Linear(d_model * (pyramid_levels + 1), d_model),
            nn.LayerNorm(d_model),
            nn.LeakyReLU(0.1),
        )

        # Final prediction head with stabilization
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),  # Stabilize final features
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size),
        )

    def forward(self, x):
        # Input safety checks
        x = torch.clamp(x, min=-10.0, max=10.0)  # Clip extreme input values

        # Step 1: Input projection
        x = self.input_proj(x)

        # Step 2: Positional encoding
        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)

        # Step 3: Pyramid pooling
        pyramid_levels = self.pyramid_pool(x)

        # Step 4: Encode each level with safety
        encoded_levels = []
        for encoder, level in zip(self.encoders, pyramid_levels, strict=True):
            encoded = encoder(level)
            encoded = torch.clamp(encoded, min=-5.0, max=5.0)  # Clip encoder outputs
            encoded_levels.append(encoded.mean(dim=1))  # Mean pooling

        # Step 5: Aggregate levels
        combined = torch.cat(encoded_levels, dim=1)
        combined = self.level_agg(combined)
        combined = torch.clamp(combined, min=-5.0, max=5.0)

        # Step 6: Predict
        return self.fc(combined)


def get_pyraformer_model(input_size, **kwargs):
    return Pyraformer(input_size=input_size, **kwargs)
