"""
src/asl/models/alphabet_mlp.py
Lightweight Multi-Layer Perceptron for static ASL alphabet classification.
"""

from typing import Tuple
import torch
import torch.nn as nn

INPUT_DIM: int = 128
NUM_CLASSES: int = 25  # 24 static letters (A-Y excluding J & Z) + 'nothing' (Idle)
DEFAULT_HIDDEN_DIMS: Tuple[int, int] = (256, 128)
DEFAULT_DROPOUT: float = 0.2


class AlphabetMLP(nn.Module):
    """
    Lightweight Multi-Layer Perceptron for 24 static ASL letters + 'nothing' (25 classes total).
    Input: 128-float deterministic normalized landmark vector (Slot 0 Left, Slot 1 Right).
    Output: 25 unnormalized class logits.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Tuple[int, int] = DEFAULT_HIDDEN_DIMS,
        dropout_rate: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
