import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbSparseAttention(nn.Module):
    def __init__(self, d_model, n_heads, local_window=12, global_stride=16, dropout=0.5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.local_window = local_window
        self.global_stride = global_stride
        self.dropout = nn.Dropout(dropout)

        assert self.head_dim * n_heads == d_model, "d_model must be divisible by n_heads"

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.shape

        # Project QKV
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)  # (batch, seq_len, d_model)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (batch, heads, seq_len, head_dim)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 1. Local Attention
        local_start = max(0, seq_len - self.local_window)
        q_local = q[:, :, local_start:, :]  # (batch, heads, local_len, head_dim)

        # 2. Global Attention
        global_indices = torch.arange(0, seq_len, self.global_stride, device=x.device)
        if len(global_indices) == 0:
            global_indices = torch.tensor([seq_len - 1], device=x.device)
        q_global = q[:, :, global_indices, :]  # (batch, heads, global_len, head_dim)

        # Combine local + global queries
        q_combined = torch.cat([q_local, q_global], dim=2)  # (batch, heads, local+global, head_dim)

        # Compute attention scores
        scores = torch.matmul(q_combined, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply mask
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(1) == 0, -1e9)

        # ProbSparse softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        output_combined = torch.matmul(attn_weights, v)  # (batch, heads, local+global, head_dim)

        # Reconstruct output
        output = torch.zeros_like(q)  # (batch, heads, seq_len, head_dim)
        local_len = q_local.shape[2]

        # Fill local segment
        output[:, :, local_start:, :] = output_combined[:, :, :local_len, :]
        # Add global segment
        output[:, :, global_indices, :] += output_combined[:, :, local_len:, :]

        # Reshape and project
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(output)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[: x.size(1), :].unsqueeze(0)
        return x


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, local_window=12, global_stride=16, d_ff=256, dropout=0.5):
        super().__init__()
        self.attention = ProbSparseAttention(
            d_model,
            n_heads,
            local_window=local_window,
            global_stride=global_stride,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Remove `vol` param
        attn_output = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class Informer(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_heads=2,
        num_layers=1,  # Fixed to 1 layer
        local_window=12,
        global_stride=16,
        d_ff=256,
        dropout=0.5,
        **kwargs,
    ):  # Dropout=0.5 + ignore extra args
        super().__init__()
        self.d_model = hidden_size

        # 1. Input Projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, self.d_model), nn.LayerNorm(self.d_model)
        )

        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(self.d_model)

        # 3. Encoder Layers
        self.encoder_layers = nn.ModuleList(
            [
                InformerEncoderLayer(
                    self.d_model,
                    num_heads,
                    local_window=local_window,
                    global_stride=global_stride,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # 4. Final Prediction Head
        self.fc = nn.Linear(self.d_model, 1)  # Fixed output_size=1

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

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)

        # Step 1: Input Projection
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # Step 2: Positional Encoding
        x = self.pos_encoder(x)

        # Step 3: Encoder Layers (1 layer)
        for layer in self.encoder_layers:
            x = layer(x)  # (batch, seq_len, d_model)

        # Step 4: Standard Pooling
        pooled = x[:, -1, :]  # (batch, d_model)

        # Step 5: Final Prediction
        return self.fc(pooled)  # (batch, 1)


def get_informer_model(input_size, **kwargs):
    return Informer(input_size=input_size, **kwargs)
