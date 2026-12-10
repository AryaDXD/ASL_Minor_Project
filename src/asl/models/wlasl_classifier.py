"""
src/asl/models/wlasl_classifier.py
Bidirectional GRU with attention pooling for isolated WLASL100 whole-word ASL recognition.
"""

import torch
import torch.nn as nn

WLASL_SEQUENCE_LENGTH: int = 32
WLASL_INPUT_DIM: int = 140
WLASL_NUM_CLASSES: int = 100
DEFAULT_WLASL_HIDDEN_DIM: int = 128
DEFAULT_WLASL_DROPOUT: float = 0.25


class WlaslBiGRU(nn.Module):
    """
    Temporal sequence classifier over T=32 x 140-float resampled trajectory tensors.
    Architecture: Linear(140, H) + LayerNorm(H) + ReLU + Dropout(p) ->
    2-layer BiGRU(H, H) -> Attention Pooling -> Linear(2H, H) + ReLU + Dropout(p) -> Linear(H, 100).
    Returns unnormalized (B, 100) logits.
    """

    def __init__(
        self,
        input_dim: int = WLASL_INPUT_DIM,
        hidden_dim: int = DEFAULT_WLASL_HIDDEN_DIM,
        num_classes: int = WLASL_NUM_CLASSES,
        dropout_rate: float = DEFAULT_WLASL_DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        seq_out, _ = self.gru(z)
        weights = torch.softmax(self.attn(seq_out), dim=1)
        pooled = torch.sum(seq_out * weights, dim=1)
        return self.head(pooled)
