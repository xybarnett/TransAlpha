import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepAR(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Original LSTM: input = covariates (x) + past observations (y_prev)
        self.lstm = nn.LSTM(
            input_size=input_size + 1,  # +1 for y_prev (autoregressive input)
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        # Output heads for Gaussian distribution (paper uses Gaussian for continuous data)
        self.mu = nn.Linear(hidden_size, 1)  # Mean
        self.sigma = nn.Linear(hidden_size, 1)  # Standard deviation
        self.epsilon = 1e-6  # Ensure sigma > 0

    def forward(self, x, y_prev=None):
        """
        Args:
            x: (batch_size, seq_len, input_size) - covariates (all numerical features)
            y_prev: (batch_size, seq_len, 1) - past observations (autoregressive input)
        Returns:
            mu: (batch_size, 1) - mean of predictive distribution
        """
        batch_size, seq_len, input_size = x.shape

        if y_prev is None:
            # Initialize y_prev with zeros if not provided (shape: batch, seq_len, 1)
            y_prev = torch.zeros(batch_size, seq_len, 1, device=x.device)
        else:
            # Reshape y_prev to (batch, seq_len, 1) to match x's sequence length
            if y_prev.dim() == 2:
                # If y_prev is (batch, 1), expand to (batch, seq_len, 1)
                y_prev = y_prev.unsqueeze(1).repeat(1, seq_len, 1)
            else:
                # Trim or pad to match x's sequence length
                y_prev = y_prev[:, :seq_len, :]  # Trim to seq_len
                if y_prev.size(1) < seq_len:
                    # Pad with zeros if too short (unlikely if pipeline is correct)
                    pad_len = seq_len - y_prev.size(1)
                    y_prev = F.pad(y_prev, (0, 0, 0, pad_len), mode="constant", value=0)

        # DeepAR forward pass

        # Concatenate covariates and past observations
        lstm_input = torch.cat([x, y_prev], dim=-1)  # (batch, seq_len, input_size + 1)

        # LSTM forward pass
        lstm_out, _ = self.lstm(lstm_input)  # (batch, seq_len, hidden_size)

        # Use last time step for prediction
        last_out = lstm_out[:, -1, :]  # (batch, hidden_size)

        # Use the Gaussian mean for the point-forecast benchmark.
        mu = self.mu(last_out)  # (batch, 1)

        return mu


def get_deepar_model(input_size, **kwargs):
    return DeepAR(input_size=input_size, **kwargs)
