import torch
import torch.nn as nn
import torch.nn.functional


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000, pe_scale=0.1):  # Scale PE to prevent large values
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe * pe_scale)  # Scale PE to 10% of original magnitude

    def forward(self, x):
        return self.pe[: x.size(1)]  # [seq_len, d_model]


class FeatureMixing(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, attn_scale=0.5):  # Stabilize attention
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = attn_scale  # Additional scaling for attention scores
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Add layer norm after projection to stabilize outputs
        self.proj_norm = nn.LayerNorm(d_model)

    def split_heads(self, qkv):
        return qkv.transpose(1, 3).unbind(2)  # (batch * features, heads, time, depth)

    def forward(self, x):
        B, T, num_variates, D = x.shape  # [B, T, F, D]

        # Invert time and variates
        x = x.transpose(1, 2)  # [B, F, T, D]
        x_reshaped = x.reshape(B * num_variates, T, D)  # [B*F, T, D]

        # QKV projection with weight normalization
        qkv = self.qkv(x_reshaped).reshape(B * num_variates, T, 3, self.num_heads, self.head_dim)
        q, k, v = self.split_heads(qkv)

        # Clip Q/K to prevent extreme attention scores
        q = torch.clamp(q, min=-5.0, max=5.0)
        k = torch.clamp(k, min=-5.0, max=5.0)

        # Attention with extra scaling and clipping
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5) * self.attn_scale  # [B*F, H, T, T]
        attn = torch.clamp(attn, min=-10.0, max=10.0)  # Prevent softmax from hitting extremes
        attn = torch.nn.functional.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Output with stabilization
        out = (attn @ v).transpose(1, 2).reshape(B * num_variates, T, D)  # [B*F, T, D]
        out = self.proj(out)
        out = self.proj_norm(out)  # Normalize after projection
        out = out.view(B, num_variates, T, D).transpose(1, 2)  # [B, T, F, D]
        return out


class iTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.feature_mixing = FeatureMixing(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        # Reduce FFN expansion to prevent amplification (4*d_model → 2*d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),  # Smaller expansion
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        # Add residual scaling to prevent cumulative growth
        self.residual_scale = nn.Parameter(torch.tensor(0.5))  # Learnable scale

    def forward(self, x):
        # Scale residual to prevent explosion
        residual = x
        x = residual + self.residual_scale * self.dropout(self.feature_mixing(self.norm1(x)))
        residual = x
        x = residual + self.residual_scale * self.dropout(self.ffn(self.norm2(x)))
        return x


class iTransformer(nn.Module):
    feature_expansion = True

    def __init__(self, input_size, seq_len, d_model=48, num_heads=2, num_layers=2, dropout=0.3):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.num_variates = input_size

        # Add input normalization before embedding
        self.input_norm = nn.LayerNorm(input_size)
        self.embedding = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len)
        self.blocks = nn.ModuleList(
            [iTransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)]
        )
        # Reduce final layer dimensionality gradually to prevent extremes
        self.head = nn.Sequential(
            nn.Linear(self.num_variates * d_model, 512),  # Smaller first layer
            nn.LayerNorm(512),  # Stabilize
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        B, T, num_variates = x.shape  # [B, T, F]

        # Step 1: Normalize input first
        x = self.input_norm(x)  # [B, T, F]

        # Step 2: Embed with clipping
        x = x.unsqueeze(-1)  # [B, T, F, 1]
        x = self.embedding(x)  # [B, T, F, D]
        x = torch.clamp(x, min=-2.0, max=2.0)  # Prevent large embeddings

        # Step 3: Add positional encoding
        pe = self.pos_encoder(x)  # [T, D]
        pe = pe.unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
        x = x + pe  # [B, T, F, D]

        # Step 4: Process through blocks with residual scaling
        for block in self.blocks:
            x = block(x)  # [B, T, F, D]
            x = torch.clamp(x, min=-5.0, max=5.0)  # Clip after each block

        # Step 5: Combine variates with clipping
        x = x[:, -1, :, :]  # [B, F, D]
        x = x.flatten(1)  # [B, F*D]
        x = torch.clamp(x, min=-10.0, max=10.0)  # Prevent extreme values in final head

        # Step 6: Predict with final clipping
        x = self.head(x)  # [B, 1]
        return torch.clamp(x.squeeze(-1), min=-5.0, max=5.0)


def get_itransformer_model(input_size, **kwargs):
    return iTransformer(
        input_size=input_size,
        seq_len=kwargs["seq_len"],
        d_model=kwargs.get("d_model", 32),  # Smaller d_model reduces activation magnitude
        num_heads=kwargs.get("num_heads", 2),
        num_layers=kwargs.get("num_layers", 2),
        dropout=kwargs.get("dropout", 0.4),  # Higher dropout to regularize
    )
