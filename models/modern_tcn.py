import torch.nn as nn
import torch.nn.functional as F


class ReparamLargeKernelConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        small_kernel=3,
        small_kernel_merged=False,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.small_kernel = small_kernel
        padding = kernel_size // 2

        if small_kernel_merged:
            self.lkb_reparam = nn.Conv1d(
                in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=True
            )
        else:
            self.lkb_origin = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    padding,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
            if small_kernel is not None:
                assert small_kernel <= kernel_size, "Small kernel can't exceed large kernel"
                self.small_conv = nn.Sequential(
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        small_kernel,
                        stride,
                        small_kernel // 2,
                        groups=groups,
                        bias=False,
                    ),
                    nn.BatchNorm1d(out_channels),
                )

    def forward(self, x):
        if hasattr(self, "lkb_reparam"):
            return self.lkb_reparam(x)
        out = self.lkb_origin(x)
        if hasattr(self, "small_conv"):
            out += self.small_conv(x)
        return out

    def merge_kernel(self):
        if hasattr(self, "lkb_reparam"):
            return

        # Fuse large kernel + batch norm
        conv = self.lkb_origin[0]
        bn = self.lkb_origin[1]
        kernel = conv.weight
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        eq_kernel = kernel * t
        eq_bias = beta - running_mean * gamma / std

        # Add small kernel contribution
        if hasattr(self, "small_conv"):
            small_conv = self.small_conv[0]
            small_bn = self.small_conv[1]
            small_kernel = small_conv.weight
            small_running_mean = small_bn.running_mean
            small_running_var = small_bn.running_var
            small_gamma = small_bn.weight
            small_beta = small_bn.bias
            small_std = (small_running_var + eps).sqrt()
            small_t = (small_gamma / small_std).reshape(-1, 1, 1)
            small_eq_kernel = small_kernel * small_t
            small_eq_bias = small_beta - small_running_mean * small_gamma / small_std

            # Pad small kernel to match large kernel size
            pad_left = (self.kernel_size - self.small_kernel) // 2
            pad_right = self.kernel_size - self.small_kernel - pad_left
            small_eq_kernel = F.pad(small_eq_kernel, (pad_left, pad_right))

            eq_kernel += small_eq_kernel
            eq_bias += small_eq_bias

        # Create reparameterized conv
        self.lkb_reparam = nn.Conv1d(
            conv.in_channels,
            conv.out_channels,
            self.kernel_size,
            conv.stride,
            conv.padding,
            groups=conv.groups,
            bias=True,
        )
        self.lkb_reparam.weight.data = eq_kernel
        self.lkb_reparam.bias.data = eq_bias

        # Clean up original layers
        self.__delattr__("lkb_origin")
        if hasattr(self, "small_conv"):
            self.__delattr__("small_conv")


class ModernTCNBlock(nn.Module):
    def __init__(
        self, hidden_size, num_vars, large_kernel=15, small_kernel=3, ffn_ratio=1, dropout=0.5
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_vars = num_vars  # Number of input features (e.g., 400)

        # Feature-Wise Conv
        self.dw_conv = ReparamLargeKernelConv(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=large_kernel,
            groups=1,
            small_kernel=small_kernel,
        )
        self.norm = nn.BatchNorm1d(hidden_size)

        # Minimal FFN
        d_ffn = hidden_size * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(num_vars, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, num_vars),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x shape: (batch, hidden_size, num_vars, seq_len) → (B, D, M, N)
        residual = x
        B, D, M, N = x.shape  # D=hidden_size, M=num_vars, N=seq_len

        # Step 1: Feature-Wise Conv

        x = x.reshape(B, D, M * N)  # (B, D, M*N) → conv over merged M*N dimension
        x = self.dw_conv(x)  # (B, D, M*N) → output channels = D (hidden_size)
        x = x.reshape(B, D, M, N)  # (B, D, M, N) → restore shape

        # Step 2: BatchNorm

        # Reshape to (B*M*N, D) → batch norm over D (hidden_size)
        x = x.permute(0, 2, 3, 1)  # (B, M, N, D) → reorder to (batch, vars, seq, hidden)
        x = x.reshape(
            B * M * N, D
        )  # (B*M*N, D) → batch = all (vars+seq) combinations, channels = D
        x = self.norm(x)  # (B*M*N, D) → batch norm over D (matches hidden_size)
        x = x.reshape(B, M, N, D)  # (B, M, N, D) → restore
        x = x.permute(0, 3, 1, 2)  # (B, D, M, N) → back to original shape

        # Step 3: FFN

        x = x.permute(0, 1, 3, 2)  # (B, D, N, M)
        x = x.reshape(B * D * N, M)  # (B*D*N, M) → input to FFN (num_vars)
        x = self.ffn(x)  # (B*D*N, M) → output (num_vars)
        x = x.reshape(B, D, N, M)  # (B, D, N, M)
        x = x.permute(0, 1, 3, 2)  # (B, D, M, N) → restore shape

        # Step 4: Residual Connection

        return x + residual


class ModernTCN(nn.Module):
    feature_expansion = True

    def __init__(
        self,
        input_size,
        hidden_size=32,
        num_layers=2,
        dropout=0.5,
        output_size=1,
        large_kernel=9,
        small_kernel=3,
        ffn_ratio=1,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size  # Explicitly store hidden_size
        self.num_layers = num_layers

        # Input Projection
        self.input_proj = nn.Sequential(nn.Linear(1, hidden_size), nn.LayerNorm(hidden_size))

        # ModernTCN Layers
        self.layers = nn.ModuleList(
            [
                ModernTCNBlock(
                    hidden_size=hidden_size,
                    num_vars=input_size,
                    large_kernel=large_kernel,
                    small_kernel=small_kernel,
                    ffn_ratio=ffn_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Prediction Head
        self.fc = nn.Linear(hidden_size * input_size, output_size)

        # Weight Initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def project(self, x):
        # Linear projects the trailing singleton to D, then move D before M and N.
        return self.input_proj(x.unsqueeze(-1)).permute(0, 3, 2, 1).contiguous()

    def forward(self, x):
        B, _, M = x.shape
        D = self.hidden_size
        x = self.project(x)

        # Step 2: Pass Through ModernTCN Layers
        for layer in self.layers:
            x = layer(x)  # (B, D, M, N) → uses fixed block with correct BatchNorm

        # Step 3: Pooling + Prediction
        x = x[..., -1]  # (B, D, M) → keep last time step
        x = x.reshape(B, D * M)  # (B, D*M) → flatten hidden + vars
        return self.fc(x)  # (B, 1)

    def prepare_for_inference(self):
        """Optimize for inference (merge kernels)"""
        for m in self.modules():
            if hasattr(m, "merge_kernel"):
                m.merge_kernel()


def get_modern_tcn_model(input_size, **kwargs):
    return ModernTCN(input_size=input_size, **kwargs)
