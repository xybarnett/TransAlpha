import torch.nn as nn


class BaselineGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, output_size):
        super().__init__()

        # Input projection to hidden space
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.LayerNorm(hidden_size)
        )

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bias=True,
        )
        # Output head
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size) → e.g., (512, 16, 400)

        # Step 1: Project input to hidden space
        x = self.input_proj(x)  # (batch_size, seq_len, hidden_size)

        # Step 2: GRU forward pass
        gru_out, _ = self.gru(x)  # (batch_size, seq_len, hidden_size)

        # Step 3: Use last time step
        last_step = gru_out[:, -1, :]  # (batch_size, hidden_size)

        # Step 4: Linear output
        return self.fc(last_step)  # (batch_size, output_size)


def get_gru_model(input_size, **kwargs):
    """Config-driven model factory: all hyperparameters come from model_configs.py"""
    return BaselineGRU(input_size=input_size, **kwargs)
