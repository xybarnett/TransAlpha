import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard positional encoding from PatchTST paper"""

    def __init__(self, d_model, max_patches=1000):
        super().__init__()
        position = torch.arange(max_patches).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_patches, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch_size, num_patches, d_model)
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class PatchEmbedding(nn.Module):
    def __init__(self, input_size, patch_size, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(input_size * patch_size, d_model)  # Flatten + project
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)
        batch_size, seq_len, input_size = x.shape

        # Official logic: pad if seq_len not divisible by patch_size
        if seq_len % self.patch_size != 0:
            pad_len = self.patch_size - (seq_len % self.patch_size)
            x = F.pad(x, (0, 0, 0, pad_len))  # Pad sequence dimension
            seq_len += pad_len

        num_patches = seq_len // self.patch_size
        # Reshape to patches: (batch, num_patches, patch_size*input_size)
        x = x.reshape(batch_size, num_patches, self.patch_size * input_size)
        return self.norm(self.proj(x))  # (batch, num_patches, d_model)


class SparseAttention(nn.Module):
    def __init__(self, d_model, num_heads, local_window=3, global_k=2):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.local_window = local_window
        self.global_k = global_k
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

    def forward(self, x):
        # x: (batch_size, num_patches, d_model)
        num_patches = x.size(1)

        # 1. Local attention mask: allow [i-local, i+local]
        local_mask = torch.ones(num_patches, num_patches, device=x.device, dtype=torch.bool)
        for i in range(num_patches):
            start = max(0, i - self.local_window)
            end = min(num_patches, i + self.local_window + 1)
            local_mask[i, start:end] = False  # False = allow attention

        # 2. Global attention mask: allow first/last k patches
        global_mask = torch.ones_like(local_mask)
        if num_patches >= 2 * self.global_k:
            global_indices = torch.cat(
                [
                    torch.arange(self.global_k, device=x.device),
                    torch.arange(num_patches - self.global_k, num_patches, device=x.device),
                ]
            )
        else:
            global_indices = torch.arange(
                num_patches, device=x.device
            )  # Fallback if patches are few
        global_mask[:, global_indices] = False

        # Combine masks: True = mask
        attn_mask = local_mask & global_mask
        return self.attn(x, x, x, attn_mask=attn_mask)[0]


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward=256, dropout=0.5):
        super().__init__()
        self.self_attn = SparseAttention(d_model, num_heads)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, x):
        # Official residual connection order
        x_norm = self.norm1(x)
        attn_out = self.self_attn(x_norm)
        x = x + self.dropout1(attn_out)

        x_norm2 = self.norm2(x)
        ffn_out = self.linear2(self.dropout1(self.activation(self.linear1(x_norm2))))
        x = x + self.dropout2(ffn_out)
        return x


class PatchTST(nn.Module):
    def __init__(
        self,
        input_size,
        patch_size=4,
        d_model=64,
        num_heads=2,
        num_layers=1,
        dropout=0.5,
        dim_feedforward=256,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model

        # 1. Patch Embedding
        self.patch_embed = PatchEmbedding(input_size, patch_size, d_model)

        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # 3. Transformer Encoder
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model, num_heads, dim_feedforward=dim_feedforward, dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )

        # 4. Official Aggregation: Learnable aggregation token
        self.agg_token = nn.Parameter(torch.randn(1, 1, d_model))  # (1,1,d_model)

        # 5. Final Prediction Head
        self.fc = nn.Linear(d_model, 1)  # Fixed output_size=1

        # Weight Initialization

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Parameter):
                nn.init.xavier_uniform_(m.data)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)

        # Step 1: Patch Embedding
        x = self.patch_embed(x)  # (batch, num_patches, d_model)

        # Step 2: Positional Encoding
        x = self.pos_encoder(x)

        # Step 3: Add Aggregation Token (official design)
        batch_size = x.size(0)
        agg_token = self.agg_token.repeat(batch_size, 1, 1)  # (batch, 1, d_model)
        x = torch.cat([agg_token, x], dim=1)  # (batch, num_patches+1, d_model)

        # Step 4: Transformer Encoding (1 layer)
        for layer in self.encoder_layers:
            x = layer(x)  # (batch, num_patches+1, d_model)

        # Step 5: Use Aggregation Token for Prediction
        x = x[:, 0, :]  # (batch, d_model)

        # Step 6: Final Prediction
        return self.fc(x)  # (batch, 1)


def get_patchtst_model(input_size, **kwargs):
    return PatchTST(input_size=input_size, **kwargs)
