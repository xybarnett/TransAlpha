import torch.nn as nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.5):
        super().__init__()

        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

        nn.utils.parametrizations.weight_norm(self.conv1)
        nn.utils.parametrizations.weight_norm(self.conv2)
        if self.downsample is not None:
            nn.utils.parametrizations.weight_norm(self.downsample)

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.5):
        super().__init__()
        layers = []
        num_levels = len(num_channels)

        for i in range(num_levels):
            dilation_size = 2**i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]

            layers.append(
                TemporalBlock(
                    n_inputs=in_channels,
                    n_outputs=out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size,
                    dropout=dropout,
                )
            )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (batch, seq_len, input_size) → (batch, input_size, seq_len)
        y = self.network(x)  # (batch, num_channels[-1], seq_len)
        return y.permute(0, 2, 1)  # (batch, seq_len, num_channels[-1])


def get_tcn_model(input_size, hidden_size=64, num_layers=1, dropout=0.5, kernel_size=3, **kwargs):
    num_channels = [hidden_size] * num_layers

    class TCNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.tcn = TemporalConvNet(
                num_inputs=input_size,
                num_channels=num_channels,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            self.fc = nn.Linear(hidden_size, 1)
            nn.utils.parametrizations.weight_norm(self.fc)

        def forward(self, x):
            tcn_out = self.tcn(x)  # (batch, seq_len, hidden_size)
            last_step = tcn_out[:, -1, :]  # Standard last-step pooling
            return self.fc(last_step)  # (batch, 1)

    return TCNModel()
