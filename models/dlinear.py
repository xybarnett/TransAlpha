import torch.nn as nn
import torch.nn.functional as F


class DLinear(nn.Module):
    """DLinear with Trend-Seasonal Decomposition + BatchNorm (compatible with all PyTorch versions)"""

    def __init__(
        self,
        input_size,
        hidden_size=None,
        num_layers=None,
        dropout=0.1,
        output_size=1,
        trend_window=24,
        batch_norm=True,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size  # Number of features (D)
        self.trend_window = trend_window  # Window size for moving average
        self.batch_norm = batch_norm  # Stabilize gradients

        # BatchNorm
        if self.batch_norm:
            self.bn_trend = nn.BatchNorm1d(input_size)
            self.bn_seasonal = nn.BatchNorm1d(input_size)

        # Linear layers for trend + seasonal
        self.trend_linear = nn.Linear(input_size, output_size)
        self.seasonal_linear = nn.Linear(input_size, output_size)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Weight initialization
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
        """Fixed moving average (explicit kwargs for unfold — compatible with all PyTorch versions)"""
        # x: (batch_size, seq_len, input_size) → (B, T, D)
        batch_size, seq_len, input_size = x.shape

        # Step 1: Pad left/right to preserve sequence length
        pad_left = window_size // 2
        pad_right = window_size - pad_left - 1  # Total padding = window_size - 1
        x_padded = F.pad(x, (0, 0, pad_left, pad_right), mode="reflect")  # (B, T + pad, D)

        # Step 2: Unfold to sliding windows
        windows = x_padded.unfold(dimension=1, size=window_size, step=1)  # (B, T, D, window_size)

        # Step 3: Compute moving average over windows
        trend = windows.mean(dim=-1)  # (B, T, D) → same shape as input x
        return trend

    def forward(self, x):
        # x: (batch_size, seq_len, input_size) → (B, T, D)

        # Step 1: Trend-Seasonal Decomposition (fixed moving average)
        trend = self.moving_average(x, self.trend_window)  # (B, T, D)
        seasonal = x - trend  # (B, T, D)

        # Step 2: BatchNorm (stabilizes gradients)
        if self.batch_norm:
            # BN expects (B, D, T) → reshape, apply, reshape back
            trend = self.bn_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, D)
            seasonal = self.bn_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, D)

        # Step 3: Use last time step
        trend_last = trend[:, -1, :]  # (B, D)
        seasonal_last = seasonal[:, -1, :]  # (B, D)

        # Step 4: Linear prediction + dropout
        trend_pred = self.trend_linear(self.dropout(trend_last))  # (B, 1)
        seasonal_pred = self.seasonal_linear(self.dropout(seasonal_last))  # (B, 1)

        # Step 5: Fusion (sum trend + seasonal)
        final_pred = trend_pred + seasonal_pred  # (B, output_size)

        return final_pred


# Model Factory
def get_dlinear_model(input_size, **kwargs):
    return DLinear(input_size=input_size, **kwargs)
