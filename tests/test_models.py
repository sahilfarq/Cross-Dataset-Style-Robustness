from __future__ import annotations

import torch

from src.models import create_model


def test_small_cnn_forward_shape():
    model = create_model("small_cnn", num_classes=43)
    outputs = model(torch.randn(2, 3, 96, 96))
    assert outputs.shape == (2, 43)


def test_deep_cnn_forward_shape():
    model = create_model("deep_cnn", num_classes=10)
    outputs = model(torch.randn(2, 3, 96, 96))
    assert outputs.shape == (2, 10)


def test_resnet18_forward_shape_without_pretrained_weights():
    model = create_model("resnet18", num_classes=10, pretrained=False)
    outputs = model(torch.randn(2, 3, 96, 96))
    assert outputs.shape == (2, 10)
