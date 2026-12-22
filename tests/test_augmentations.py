from __future__ import annotations

import numpy as np
from PIL import Image

from src.augmentations import DomainRandomizationTransform, apply_style_randomization


def _sample_rgb_image() -> Image.Image:
    canvas = np.zeros((96, 96, 3), dtype=np.uint8)
    canvas[16:80, 24:72, 0] = 220
    canvas[20:76, 28:68, 1] = 120
    canvas[24:72, 32:64, 2] = 40
    return Image.fromarray(canvas, mode="RGB")


def test_style_randomization_is_reproducible():
    source = _sample_rgb_image()
    transform_a = DomainRandomizationTransform(severity=0.6, mode="full", seed=4107)
    transform_b = DomainRandomizationTransform(severity=0.6, mode="full", seed=4107)
    image_a = transform_a(source)
    image_b = transform_b(source)
    assert np.array_equal(np.asarray(image_a), np.asarray(image_b))


def test_style_randomization_preserves_rgb_shape():
    source = _sample_rgb_image()
    augmented = apply_style_randomization(
        source,
        severity=0.5,
        rng=np.random.default_rng(7),
        geometric=True,
        photometric=True,
        sensor=True,
    )
    assert augmented.mode == "RGB"
    assert augmented.size == source.size


def test_severity_changes_the_output_image():
    source = _sample_rgb_image()
    clean = apply_style_randomization(
        source,
        severity=0.0,
        rng=np.random.default_rng(11),
        geometric=True,
        photometric=True,
        sensor=True,
    )
    shifted = apply_style_randomization(
        source,
        severity=0.7,
        rng=np.random.default_rng(11),
        geometric=True,
        photometric=True,
        sensor=True,
    )
    assert not np.array_equal(np.asarray(clean), np.asarray(shifted))
