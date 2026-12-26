import torch
import torch.nn as nn
import torch.nn.functional as F


class TiDE(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.1,
        output_size=1,
        embed_dim=32,
        num_kernels=3,
        future_feat_size=0,
        batch_norm=True,
        embed_norm=True,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size
        self.future_feat_size = future_feat_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_kernels = num_kernels
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = batch_norm
        self.embed_norm = embed_norm  # LayerNorm for embeddings

        # 1. Temporal Embeddings

        # Smaller initialization scale (0.01 vs. 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1000, embed_dim) * 0.01)
        self.past_feat_embed = nn.Linear(input_size, embed_dim)
        if future_feat_size > 0:
            self.future_feat_embed = nn.Linear(future_feat_size, embed_dim)

        # LayerNorm for embeddings
        if self.embed_norm:
            self.embed_ln = nn.LayerNorm(embed_dim)

        # 2. Context Aggregation

        self.kernels = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, hidden_size, kernel_size=k, padding=(k - 1) // 2)
                for k in range(1, num_kernels + 1)
            ]
        )

        # Dense Stack: CORRECT ORDER → Linear → BatchNorm → ReLU → Dropout
        dense_layers = []
        prev_dim = hidden_size
        for _ in range(num_layers):
            dense_layers.append(nn.Linear(prev_dim, hidden_size))  # Linear first
            if batch_norm:
                dense_layers.append(nn.BatchNorm1d(hidden_size))  # BatchNorm after Linear
            dense_layers.append(nn.ReLU())  # Activation
            dense_layers.append(self.dropout)  # Dropout last
            prev_dim = hidden_size
        self.dense_stack = nn.Sequential(*dense_layers)

        # 3. Future Context Projection

        if future_feat_size > 0:
            self.future_proj = nn.Sequential(
                nn.Linear(embed_dim, hidden_size),
                nn.BatchNorm1d(hidden_size) if batch_norm else nn.Identity(),
                nn.ReLU(),
                self.dropout,
            )

        # 4. Final Prediction Head

        pred_input_dim = hidden_size + (hidden_size if future_feat_size > 0 else 0)
        self.pred_head = nn.Linear(pred_input_dim, output_size)
        # Smaller initialization for prediction head
        nn.init.xavier_uniform_(self.pred_head.weight, gain=0.1)

        # Weight Initialization

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.pred_head:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def moving_average(self, x, window_size):
        """Reused from DLinear/RLinear"""
        batch_size, seq_len, input_size = x.shape
        pad_left = window_size // 2
        pad_right = window_size - pad_left - 1
        x_padded = F.pad(x, (0, 0, pad_left, pad_right), mode="reflect")
        windows = x_padded.unfold(dimension=1, size=window_size, step=1)
        return windows.mean(dim=-1)

    def forward(self, x, future_feats=None):
        batch_size, seq_len, _ = x.shape

        # Step 1: Temporal Embedding

        past_feat_emb = self.past_feat_embed(x)  # (B, T_in, E)
        pos_emb = self.pos_embed[:, :seq_len, :]  # (1, T_in, E)
        x_emb = past_feat_emb + pos_emb  # (B, T_in, E)

        # LayerNorm for embeddings
        if self.embed_norm:
            x_emb = self.embed_ln(x_emb)  # (B, T_in, E)

        # Step 2: Context Aggregation

        x_emb_conv = x_emb.permute(0, 2, 1)  # (B, E, T_in)
        kernel_outputs = []
        for conv in self.kernels:
            kernel_out = conv(x_emb_conv)  # (B, H, T_in)
            if kernel_out.shape[2] != seq_len:
                kernel_out = F.interpolate(
                    kernel_out, size=seq_len, mode="linear", align_corners=False
                )
            kernel_outputs.append(kernel_out)

        kernel_agg = torch.mean(torch.stack(kernel_outputs, dim=0), dim=0)  # (B, H, T_in)
        kernel_agg = kernel_agg.permute(0, 2, 1)  # (B, T_in, H)

        # Step 3: Dense Stack

        batch_time = batch_size * seq_len
        dense_input = kernel_agg.reshape(batch_time, self.hidden_size)  # (B*T_in, H)
        dense_out_flat = self.dense_stack(dense_input)  # (B*T_in, H)
        dense_out = dense_out_flat.reshape(batch_size, seq_len, self.hidden_size)  # (B, T_in, H)

        # Step 4: Past Context Aggregation

        past_agg = dense_out.mean(dim=1)  # (B, H)

        # Step 5: Future Context Processing

        if self.future_feat_size > 0 and future_feats is not None:
            future_emb = self.future_feat_embed(future_feats)  # (B, E)
            if self.embed_norm:
                future_emb = self.embed_ln(future_emb)  # Stabilize future embeddings
            future_proj = self.future_proj(future_emb)  # (B, H)
            fusion = torch.cat([past_agg, future_proj], dim=1)  # (B, 2H)
        else:
            fusion = past_agg  # (B, H)

        # Step 6: Final Prediction

        pred = self.pred_head(self.dropout(fusion))  # (B, output_size)

        return pred


def get_tide_model(input_size, **kwargs):
    return TiDE(input_size=input_size, **kwargs)
