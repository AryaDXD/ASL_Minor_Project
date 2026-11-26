"""
src/asl/models/dynamic_jz.py
Compact GRU sequence classifier for dynamic ASL letters ('J', 'Z') vs 'Non-Dynamic'.
"""

from typing import List
import torch
import torch.nn as nn

DYNAMIC_SEQUENCE_LENGTH: int = 24
DYNAMIC_INPUT_DIM: int = 140
DYNAMIC_NUM_CLASSES: int = 3
DEFAULT_DYNAMIC_HIDDEN_DIM: int = 64
DEFAULT_DYNAMIC_DROPOUT: float = 0.2
DYNAMIC_CLASSES: List[str] = ["J", "Z", "Non-Dynamic"]


class DynamicJZGRU(nn.Module):
    """
    Lightweight temporal sequence classifier over 24-frame x 140-float trajectory tensors.
    Architecture: Linear(140, 64) + ReLU + Dropout(0.2) + GRU(64, 64) + Linear(64, 3).
    Outputs 3 unnormalized logits ordered as DYNAMIC_CLASSES = ["J", "Z", "Non-Dynamic"].
    """

    def __init__(
        self,
        input_dim: int = DYNAMIC_INPUT_DIM,
        hidden_dim: int = DEFAULT_DYNAMIC_HIDDEN_DIM,
        num_classes: int = DYNAMIC_NUM_CLASSES,
        dropout_rate: float = DEFAULT_DYNAMIC_DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        out, _ = self.gru(z)
        return self.head(out[:, -1, :])
