import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeasonalTrendDecomposition(nn.Module):
    """Standard decomposition from Autoformer paper (no noise filtering)"""

    def __init__(self, d_model, kernel_size=3):
        super().__init__()
        # Seasonal filter (small kernel for short-term fluctuations)
        self.seasonal_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        # Trend filter (large kernel for long-term smooth trends)
        self.trend_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size * 3,
            padding=(kernel_size * 3) // 2,
            groups=d_model,
        )

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x_transposed = x.transpose(1, 2)  # (batch_size, d_model, seq_len)
        seasonal = self.seasonal_conv(x_transposed).transpose(1, 2)  # (batch, seq_len, d_model)
        trend = self.trend_conv(x_transposed).transpose(1, 2)  # (batch, seq_len, d_model)
        return seasonal, trend


class AutoCorrelation(nn.Module):
    """Standard auto-correlation from Autoformer paper (no correlation filtering)"""

    def __init__(self, d_model, num_heads=2):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.shape

        # Project QKV and split into heads
        qkv = self.qkv_proj(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv.unbind(0)

        # Auto-correlation (official logic)
        attn_output = self._auto_correlation(q, k, v)

        # Reshape and project
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        )
        return self.out_proj(attn_output)

    def _auto_correlation(self, q, k, v):
        # q, k, v: (batch, heads, seq_len, head_dim)
        batch_size, num_heads, seq_len, dim = q.shape

        # Raw correlation scores (no threshold filtering)
        corr = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dim)
        attn_weights = F.softmax(corr, dim=-1)
        return torch.matmul(attn_weights, v)


class AutoformerLayer(nn.Module):
    """Standard Autoformer layer"""

    def __init__(self, d_model, num_heads=2, dropout=0.3, d_ff=None, kernel_size=3):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff is not None else d_model * 4

        # Decomposition + Attention + FFN
        self.decomp = SeasonalTrendDecomposition(d_model, kernel_size)
        self.attention = AutoCorrelation(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, self.d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_ff, d_model),
        )

        # Normalization + Dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        seasonal, trend = self.decomp(x)

        # Seasonal branch: Attention + Residual
        seasonal_attn = self.attention(seasonal)
        seasonal = self.norm1(seasonal + self.dropout(seasonal_attn))

        # Trend branch: Direct pass
        trend = self.norm2(trend)

        # Combine + FFN Residual
        x = seasonal + trend
        x = x + self.dropout(self.ffn(x))
        return x


# Corrected Autoformer


class Autoformer(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_heads=2,
        num_layers=3,
        dropout=0.3,
        d_ff=128,
        kernel_size=3,
        **kwargs,
    ):  # Add **kwargs to ignore output_size
        super().__init__()
        self.hidden_size = hidden_size

        # 1. Input Projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.LayerNorm(hidden_size)
        )

        # 2. Autoformer Layers
        self.layers = nn.ModuleList(
            [
                AutoformerLayer(hidden_size, num_heads, dropout, d_ff, kernel_size)
                for _ in range(num_layers)
            ]
        )

        # 3. Final Prediction Head
        self.fc = nn.Linear(hidden_size, 1)

        # Weight Initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)

        # Step 1: Input Projection
        x = self.input_proj(x)  # (batch, seq_len, hidden_size)

        # Step 2: Autoformer Layers
        for layer in self.layers:
            x = layer(x)  # (batch, seq_len, hidden_size)

        # Step 3: Standard Pooling
        pooled = x[:, -1, :]  # (batch, hidden_size)

        # Step 4: Final Prediction
        return self.fc(pooled)  # (batch, 1)


def get_autoformer_model(input_size, **kwargs):
    return Autoformer(input_size=input_size, **kwargs)
