"""ASL classification model architectures."""

from .alphabet_mlp import INPUT_DIM, NUM_CLASSES, AlphabetMLP

__all__ = ["AlphabetMLP", "NUM_CLASSES", "INPUT_DIM"]
