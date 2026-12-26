import torch.nn as nn
import torch.nn.functional as F


class RLinear(nn.Module):
    """RLinear (Residual Linear Model) + BatchNorm (fixes NaN losses)"""

    def __init__(
        self,
        input_size,
        hidden_size=None,
        num_layers=None,
        dropout=0.1,
        output_size=1,
        residual_windows=[6, 12, 24],
        batch_norm=True,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size  # Number of features
        self.residual_windows = residual_windows  # Multi-scale window sizes
        self.K = len(residual_windows)  # Number of residual components
        self.batch_norm = batch_norm  # Stabilize gradients
        self.dropout = nn.Dropout(dropout)  # Regularization

        # 1. BatchNorm

        if self.batch_norm:
            self.bn_components = nn.ModuleList([nn.BatchNorm1d(input_size) for _ in range(self.K)])
            self.bn_global = nn.BatchNorm1d(input_size)

        # 2. Linear Layers

        # Component-specific linear layers
        self.component_linears = nn.ModuleList(
            [nn.Linear(input_size, output_size) for _ in range(self.K)]
        )
        # Global residual linear layer
        self.global_linear = nn.Linear(input_size, output_size)

        # Weight Initialization

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def moving_average(self, x, window_size):
        batch_size, seq_len, input_size = x.shape
        pad_left = window_size // 2
        pad_right = window_size - pad_left - 1
        x_padded = F.pad(x, (0, 0, pad_left, pad_right), mode="reflect")  # (B, T+pad, D)
        # Unfold with explicit kwargs
        windows = x_padded.unfold(dimension=1, size=window_size, step=1)  # (B, T, D, w)
        return windows.mean(dim=-1)  # (B, T, D)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size) → (B, T, D)

        # Step 1: Compute Multi-Scale Residual Components

        residual_components = []
        for w in self.residual_windows:
            ma = self.moving_average(x, w)  # (B, T, D) → moving average for window w
            residual = x - ma  # (B, T, D) → residual component
            residual_components.append(residual)

        # Step 2: BatchNorm for Stability

        if self.batch_norm:
            # Process each residual component with its own BN
            residual_components = [
                bn(comp.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, D) → BN → (B, T, D)
                for comp, bn in zip(residual_components, self.bn_components)
            ]
            # BatchNorm for global residual input
            x_global = self.bn_global(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, D)
        else:
            x_global = x

        # Step 3: Extract Last Time Step

        comp_last = [comp[:, -1, :] for comp in residual_components]  # List of (B, D)
        global_last = x_global[:, -1, :]  # (B, D)

        # Step 4: Linear Prediction + Dropout

        comp_preds = [
            self.component_linears[k](self.dropout(comp_last[k]))  # (B, 1) per component
            for k in range(self.K)
        ]
        global_pred = self.global_linear(self.dropout(global_last))  # (B, 1)

        # Step 5: Fusion

        final_pred = global_pred + sum(comp_preds)  # (B, output_size)

        return final_pred


def get_rlinear_model(input_size, **kwargs):
    return RLinear(input_size=input_size, **kwargs)
