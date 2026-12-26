import torch
import torch.nn as nn


class Temporal2DTransformer(nn.Module):
    """TimesNet core 1D→2D transformation (period-based grid reshape)"""

    def __init__(self, period: int):
        super().__init__()
        self.period = period

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, alpha_dim = x.shape
        valid_seq_len = (seq_len // self.period) * self.period
        x_trimmed = x[:, :valid_seq_len, :]
        num_periods = valid_seq_len // self.period
        x_2d = x_trimmed.permute(0, 2, 1).view(batch_size, alpha_dim, num_periods, self.period)
        return x_2d


class TimesBlock(nn.Module):
    """TimesNet residual block"""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0.5
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=(kernel_size - 1) // 2
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=out_channels,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = (
            nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )

        nn.utils.parametrizations.weight_norm(self.conv1)
        nn.utils.parametrizations.weight_norm(self.conv2)
        if self.downsample is not None:
            nn.utils.parametrizations.weight_norm(self.downsample)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        return out + residual


class TimesNetBackbone(nn.Module):
    """Stacked TimesBlocks for feature extraction"""

    def __init__(
        self, in_channels: int, hidden_size: int, num_layers: int, kernel_size: int, dropout: float
    ):
        super().__init__()
        layers = [TimesBlock(in_channels, hidden_size, kernel_size, dropout)]
        for _ in range(num_layers - 1):
            layers.append(TimesBlock(hidden_size, hidden_size, kernel_size, dropout))
        self.layers = nn.Sequential(*layers)
        self.out_features = hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def get_timesnet_model(
    input_size: int,
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.5,
    kernel_size: int = 3,
    period: int = 4,
    **kwargs,
):
    """
    Construct the single-output TimesNet adaptation.
    - Uses global shared hyperparameters
    - Ignores unused kwargs (e.g., output_size)
    - Outputs (B,1) for forecasting
    """

    class TimesNetForecastModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal_transformer = Temporal2DTransformer(period=period)
            self.backbone = TimesNetBackbone(
                in_channels=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            self.fc = nn.Linear(self.backbone.out_features, 1)  # Output (B,1)
            nn.utils.parametrizations.weight_norm(self.fc)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Input: (B, seq_len=16, input_size=400)
            x_2d = self.temporal_transformer(x)
            grid_features = self.backbone(x_2d)
            global_feat = grid_features.mean(dim=[2, 3])
            forecast = self.fc(global_feat)
            forecast = torch.clip(forecast, -2.0, 2.0)  # Stabilize financial data outliers
            return forecast

    return TimesNetForecastModel()
