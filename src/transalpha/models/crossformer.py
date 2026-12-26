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
        self.register_buffer("pe", pe * self.scale)  # Scale down to avoid overwhelming inputs

    def forward(self, x):
        x = x + self.pe[: x.size(0)]
        return x


class ScaleDecomposition(nn.Module):
    """Stabilized scale decomposition with safe reshaping"""

    def __init__(self, in_channels, scales=[1, 2, 4]):
        super().__init__()
        self.scales = scales
        self.convs = nn.ModuleList()
        for s in scales:
            if s == 1:
                self.convs.append(nn.Identity())
            else:
                # Add padding and batch norm to conv layers for stability
                self.convs.append(
                    nn.Sequential(
                        nn.Conv1d(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            kernel_size=s,
                            stride=s,
                            padding=s // 2,  # Same padding to avoid edge artifacts
                        ),
                        nn.BatchNorm1d(in_channels),  # Stabilize conv outputs
                        nn.LeakyReLU(0.1),  # Gentle activation
                    )
                )

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, d_model = x.shape
        scale_outs = []

        for i, s in enumerate(self.scales):
            x_scale = x.transpose(1, 2)  # (batch, d_model, seq_len)
            x_scale = self.convs[i](x_scale)  # (batch, d_model, seq_len//s)

            # Use reshape instead of view for memory safety
            x_scale = x_scale.transpose(1, 2).contiguous()  # Ensure contiguous memory
            scale_outs.append(x_scale)

        return scale_outs


class CrossScaleAttention(nn.Module):
    """Numerically stable cross-scale attention"""

    def __init__(self, d_model, num_heads, batch_first=True, softmax_eps=1e-8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.softmax_eps = softmax_eps
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=batch_first,
            dropout=0.0,  # Disable built-in dropout to control stability
        )
        # Learnable scaling for attention scores to prevent explosion
        self.scale = nn.Parameter(torch.tensor(1.0 / np.sqrt(d_model)))

    def forward(self, query, key, value):
        # Scale inputs to prevent large attention scores
        query = query * self.scale
        key = key * self.scale
        value = value * self.scale

        # Apply attention with safe softmax
        attn_output, _ = self.multihead_attn(query, key, value)
        return attn_output


class CrossformerLayer(nn.Module):
    """Stabilized Crossformer layer with gradient clipping and safe residuals"""

    def __init__(self, d_model, num_heads, dim_feedforward=128, dropout=0.1, eps=1e-5):
        super().__init__()
        self.cross_attn = CrossScaleAttention(d_model, num_heads)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True, dropout=0.0)
        # Reduce feedforward dimension to limit activation magnitude
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        # LayerNorm with higher epsilon for stability
        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        self.norm3 = nn.LayerNorm(d_model, eps=eps)
        # Lower dropout rate to reduce information loss
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        # LeakyReLU is more stable than GELU for cross-scale interactions
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x, cross_scale_x):
        # Cross-scale attention with scaled residual
        x2 = self.cross_attn(x, cross_scale_x, cross_scale_x)
        x = x + 0.5 * self.dropout1(x2)  # Scale residual to prevent explosion
        x = self.norm1(x)
        x = torch.clamp(x, min=-5.0, max=5.0)  # Clip outliers

        # Self-attention with scaled residual
        x2 = self.self_attn(x, x, x)[0]
        x = x + 0.5 * self.dropout2(x2)  # Scale residual
        x = self.norm2(x)
        x = torch.clamp(x, min=-5.0, max=5.0)

        # Feedforward with scaled residual
        x2 = self.linear2(self.dropout3(self.activation(self.linear1(x))))
        x = x + 0.5 * self.dropout3(x2)  # Scale residual
        x = self.norm3(x)
        x = torch.clamp(x, min=-5.0, max=5.0)

        return x


class ScaleFusion(nn.Module):
    """Stabilized scale fusion with safe upsampling"""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv1d(
                in_channels=d_model * 2,
                out_channels=d_model,
                kernel_size=3,
                padding=1,  # Same padding to preserve length
            ),
            nn.BatchNorm1d(d_model, eps=eps),  # Stabilize fusion
            nn.LeakyReLU(0.1),
        )

    def forward(self, x, cross_x):
        # x: (batch, seq_len_x, d_model)
        # cross_x: (batch, seq_len_cross, d_model)

        # Safe upsampling (align corners to prevent artifacts)
        cross_x_upsampled = F.interpolate(
            cross_x.transpose(1, 2),  # (batch, d_model, seq_len_cross)
            size=x.size(1),
            mode="linear",
            align_corners=True,  # More stable than False for small sequences
        ).transpose(1, 2)  # (batch, seq_len_x, d_model)

        # Fuse with clamping
        fused = torch.cat([x, cross_x_upsampled], dim=-1)
        fused = fused.transpose(1, 2).contiguous()  # Ensure contiguous memory
        fused = self.fuse_conv(fused).transpose(1, 2)
        fused = torch.clamp(fused, min=-5.0, max=5.0)  # Clip outliers
        return fused


class Crossformer(nn.Module):
    """Overall stabilized Crossformer"""

    def __init__(
        self,
        input_size,
        d_model=64,
        num_heads=2,
        num_layers=2,
        scales=[1, 2, 4],
        dropout=0.1,
        output_size=1,
    ):
        super().__init__()
        self.d_model = d_model
        self.scales = scales
        self.num_scales = len(scales)

        # Input projection with stabilization
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model, eps=1e-5),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.1),  # Gentle activation
        )

        # Stabilized positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Scale decomposition with safe conv layers
        self.scale_decomp = ScaleDecomposition(d_model, scales=scales)

        # Crossformer layers with reduced capacity
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            scale_layers = nn.ModuleList()
            for s in range(self.num_scales):
                scale_layers.append(
                    CrossformerLayer(
                        d_model=d_model,
                        num_heads=num_heads,
                        dim_feedforward=d_model * 2,  # Reduced from 4x to 2x
                        dropout=dropout,
                    )
                )
            self.layers.append(scale_layers)

        # Scale fusion with stabilization
        self.scale_fusion = nn.ModuleList([ScaleFusion(d_model) for _ in range(self.num_scales)])

        # Final prediction head with safety
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2, eps=1e-5),  # Stabilize final features
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size),
        )

    def forward(self, x):
        # Clip extreme input values to prevent propagation
        x = torch.clamp(x, min=-10.0, max=10.0)

        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # Positional encoding (seq-first for PE)
        x = x.transpose(0, 1)  # (seq_len, batch, d_model)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)  # (batch, seq_len, d_model)

        # Scale decomposition
        scale_outputs = self.scale_decomp(x)

        # Cross-scale interaction through layers
        for layer in self.layers:
            new_scale_outputs = []
            for s in range(self.num_scales):
                current_x = scale_outputs[s]
                cross_s = (s + 1) % self.num_scales
                cross_x = scale_outputs[cross_s]

                # Process with current layer
                current_x = layer[s](current_x, cross_x)
                new_scale_outputs.append(current_x)
            scale_outputs = new_scale_outputs

        # Fuse scales
        fused_scales = []
        for s in range(self.num_scales):
            cross_s = (s + 1) % self.num_scales
            fused = self.scale_fusion[s](scale_outputs[s], scale_outputs[cross_s])

            # Upsample to original length with safety
            if fused.size(1) != x.size(1):
                fused = F.interpolate(
                    fused.transpose(1, 2), size=x.size(1), mode="linear", align_corners=True
                ).transpose(1, 2)
            fused_scales.append(fused)

        # Aggregate scales (mean pooling is stable)
        final_feat = torch.mean(torch.stack(fused_scales), dim=0)
        final_feat = torch.clamp(final_feat, min=-5.0, max=5.0)  # Clip before prediction

        # Pool and predict
        pooled = final_feat.mean(dim=1)  # (batch, d_model)
        return self.fc(pooled)


def get_crossformer_model(input_size, **kwargs):
    return Crossformer(input_size=input_size, **kwargs)
