import torch.nn as nn
import torch.nn.functional as F


class TransAlpha_No_CSD(nn.Module):
    def __init__(self, input_size, d_model=256, num_heads=8, num_layers=3, dropout=0.1, **kwargs):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder (map num_heads → nhead for PyTorch compatibility)
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,  # Use num_heads (from pipeline) instead of nhead
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=num_layers,
        )

        # Output head (direct from transformer)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, 1)

    def forward(self, x):
        # x shape: (B, T, F) [batch, sequence, features]
        x = self.input_proj(x)  # (B, T, d_model)
        x = self.dropout(x)

        # Transformer encoder (no CSD!)
        x = self.transformer_encoder(x)  # (B, T, d_model)

        # Use last time step for prediction (no cross-scale aggregation)
        x = x[:, -1, :]  # (B, d_model)

        # Output head
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # (B, 1)

        return x


# Factory function (matches your pipeline's expected signature)
def get_transalpha_no_csd(input_size, **kwargs):
    # Pass all pipeline kwargs to the class (ignore unused ones with **kwargs)
    return TransAlpha_No_CSD(input_size=input_size, **kwargs)
