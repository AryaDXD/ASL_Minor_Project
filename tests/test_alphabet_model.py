import pytest
import torch

from asl.models.alphabet_mlp import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_DIMS,
    INPUT_DIM,
    NUM_CLASSES,
    AlphabetMLP,
)


def test_alphabet_mlp_layer_construction():
    """Verify layer construction and default hyperparameters."""
    model = AlphabetMLP()
    assert model.input_dim == INPUT_DIM
    assert model.num_classes == NUM_CLASSES
    assert model.hidden_dims == DEFAULT_HIDDEN_DIMS
    assert model.dropout_rate == DEFAULT_DROPOUT

    # Net layers: Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear
    layers = list(model.net.children())
    assert len(layers) == 7
    assert isinstance(layers[0], torch.nn.Linear)
    assert layers[0].in_features == 128
    assert layers[0].out_features == 256

    assert isinstance(layers[1], torch.nn.ReLU)

    assert isinstance(layers[2], torch.nn.Dropout)
    assert layers[2].p == 0.2

    assert isinstance(layers[3], torch.nn.Linear)
    assert layers[3].in_features == 256
    assert layers[3].out_features == 128

    assert isinstance(layers[4], torch.nn.ReLU)

    assert isinstance(layers[5], torch.nn.Dropout)
    assert layers[5].p == 0.2

    assert isinstance(layers[6], torch.nn.Linear)
    assert layers[6].in_features == 128
    assert layers[6].out_features == 25


def test_alphabet_mlp_forward_shapes():
    """Verify forward shape consistency across varying batch sizes."""
    model = AlphabetMLP()
    model.eval()

    for batch_size in [1, 4, 16, 64]:
        x = torch.randn(batch_size, INPUT_DIM, dtype=torch.float32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (batch_size, NUM_CLASSES)
        assert out.dtype == torch.float32
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


def test_alphabet_mlp_backward_gradient():
    """Verify backward gradient flow and absence of NaN gradients."""
    model = AlphabetMLP()
    model.train()

    batch_size = 8
    x = torch.randn(batch_size, INPUT_DIM, dtype=torch.float32)
    y = torch.randint(0, NUM_CLASSES, (batch_size,), dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()

    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"
            assert not torch.isinf(param.grad).any(), f"Parameter {name} has Inf gradient"
