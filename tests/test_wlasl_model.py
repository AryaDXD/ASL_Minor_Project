"""Unit tests for WlaslBiGRU model, tracer slice, and WLASL100 dataset preparation."""

import numpy as np
import torch

from asl.features import build_trajectory_tensor, resample_clip_to_fixed_length
from asl.models import (
    DEFAULT_WLASL_DROPOUT,
    DEFAULT_WLASL_HIDDEN_DIM,
    WLASL_INPUT_DIM,
    WLASL_NUM_CLASSES,
    WLASL_SEQUENCE_LENGTH,
    WlaslBiGRU,
)


def test_wlasl_bigru_constants_and_architecture():
    assert WLASL_SEQUENCE_LENGTH == 32
    assert WLASL_INPUT_DIM == 140
    assert WLASL_NUM_CLASSES == 100
    assert DEFAULT_WLASL_HIDDEN_DIM == 128
    assert DEFAULT_WLASL_DROPOUT == 0.25

    model = WlaslBiGRU()
    assert model.input_dim == 140
    assert model.hidden_dim == 128
    assert model.num_classes == 100
    assert model.dropout_rate == 0.25

    assert isinstance(model.gru, torch.nn.GRU)
    assert model.gru.bidirectional is True
    assert model.gru.num_layers == 2
    assert model.gru.batch_first is True
    assert isinstance(model.attn, torch.nn.Linear)
    assert model.attn.in_features == DEFAULT_WLASL_HIDDEN_DIM * 2
    assert model.attn.out_features == 1


def test_wlasl_bigru_forward_shapes_and_gradients():
    model = WlaslBiGRU()
    model.eval()
    for batch_size in (1, 2, 4, 8):
        x = torch.randn(batch_size, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM, dtype=torch.float32)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (batch_size, WLASL_NUM_CLASSES)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()

    model.train()
    x = torch.randn(4, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM, dtype=torch.float32)
    y = torch.randint(0, WLASL_NUM_CLASSES, (4,), dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_tracer_resampler_to_wlasl_bigru_end_to_end():
    rng = np.random.RandomState(123)
    trajs = []
    for n_frames in (12, 48):
        frames = rng.uniform(-0.5, 0.5, size=(n_frames, 128)).astype(np.float32)
        frames[:, 63] = 0.0
        frames[:, 127] = 1.0
        anchors = rng.uniform(0.1, 0.9, size=(n_frames, 8)).astype(np.float32)
        f32, a32 = resample_clip_to_fixed_length(frames, anchors)
        trajs.append(build_trajectory_tensor(f32, a32))

    batch = torch.from_numpy(np.stack(trajs, axis=0))
    model = WlaslBiGRU()
    model.train()
    logits = model(batch)
    assert logits.shape == (2, WLASL_NUM_CLASSES)
    assert torch.isfinite(logits).all()

    y = torch.tensor([3, 42], dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    assert torch.isfinite(loss)
