import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierDecomp(nn.Module):
    def __init__(self, modes=16):
        super().__init__()
        self.modes = modes

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)
        batch_size, seq_len, input_size = x.shape
        x_fft = torch.fft.fft(x, dim=1)  # (batch, seq_len, input_size)

        # Trend: retain low frequencies
        trend_fft = x_fft.clone()
        trend_fft[:, self.modes : -self.modes, :] = 0  # Zero out high frequencies
        trend = torch.fft.ifft(trend_fft, dim=1).real  # (batch, seq_len, input_size)

        # Seasonal: residual
        seasonal = x - trend
        return trend, seasonal


class FourierAttention(nn.Module):
    def __init__(self, d_model, modes=16):
        super().__init__()
        self.d_model = d_model
        self.modes = modes
        self.proj_q = nn.Linear(d_model, d_model)
        self.proj_k = nn.Linear(d_model, d_model)
        self.proj_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, d_model = x.shape

        # Project QKV
        q = self.proj_q(x)  # (batch, seq_len, d_model)
        k = self.proj_k(x)
        v = self.proj_v(x)

        # Fourier transform
        q_fft = torch.fft.fft(q, dim=1)
        k_fft = torch.fft.fft(k, dim=1)

        # Mask low frequencies
        mask = torch.zeros(seq_len, device=x.device, dtype=torch.float32)
        mask[: self.modes] = 1.0  # Keep first 'modes' frequencies
        q_fft = q_fft * mask.unsqueeze(0).unsqueeze(-1)
        k_fft = k_fft * mask.unsqueeze(0).unsqueeze(-1)

        # Frequency-domain attention
        attn_fft = (q_fft * k_fft.conj()) / (seq_len**0.5)  # (batch, seq_len, d_model)
        attn = torch.fft.ifft(attn_fft, dim=1).real  # (batch, seq_len, d_model)

        # Apply attention and project output
        out = attn * v
        return self.out_proj(out)


class FedFormerBlock(nn.Module):
    def __init__(self, d_model, modes=16, num_heads=2, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.decomp = FourierDecomp(modes=modes)
        self.attn = FourierAttention(d_model, modes=modes)

        # Feature attention
        self.feature_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        trend, seasonal = self.decomp(x)

        # Fourier attention on seasonal component
        seasonal_attn = self.attn(seasonal)
        seasonal = self.norm1(seasonal + self.dropout(seasonal_attn))

        # Feature attention
        seasonal_feat, _ = self.feature_attn(seasonal, seasonal, seasonal)
        seasonal = self.norm3(seasonal + self.dropout(seasonal_feat))

        # FFN
        seasonal_ffn = self.ffn(seasonal)
        seasonal = self.norm2(seasonal + self.dropout(seasonal_ffn))

        return trend + seasonal


class FedFormer(nn.Module):
    def __init__(
        self,
        input_size,
        d_model=64,
        hidden_size=None,
        num_layers=2,
        num_heads=2,
        modes=16,
        dropout=0.5,
        **kwargs,
    ):
        super().__init__()

        self.d_model = hidden_size if hidden_size is not None else d_model

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, self.d_model), nn.LayerNorm(self.d_model)
        )

        # FedFormer blocks
        self.blocks = nn.Sequential(
            *[
                FedFormerBlock(
                    d_model=self.d_model, modes=modes, num_heads=num_heads, dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )

        # Temporal pooling
        self.time_pool = nn.Linear(self.d_model, 1)
        self.proj_out = nn.Linear(self.d_model, 1)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size) → e.g., (512, 16, 400)
        x = self.input_proj(x)  # (batch, seq_len, d_model) → (512, 16, 64)

        x = self.blocks(x)  # (batch, seq_len, d_model)

        pool_weights = F.softmax(self.time_pool(x).squeeze(-1), dim=1)  # (batch, seq_len)
        x = torch.sum(x * pool_weights.unsqueeze(-1), dim=1)  # (batch, d_model)

        return self.proj_out(x)  # (batch_size, 1)


def get_fedformer_model(input_size, **kwargs):
    return FedFormer(input_size=input_size, **kwargs)
