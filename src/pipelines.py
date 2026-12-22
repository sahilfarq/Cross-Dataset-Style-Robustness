from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PIL import Image
import torch

from src.augmentations import ABLATION_GROUPS, DomainRandomizationTransform
from src.preprocessing import pil_to_normalized_tensor


@dataclass
class PipelineTransform:
    input_size: int
    image_transform: Callable[[Image.Image], Image.Image] | None = None

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.image_transform is not None:
            image = self.image_transform(image)
        return pil_to_normalized_tensor(image, input_size=self.input_size)


def build_train_pipeline(
    *,
    input_size: int,
    regime: str,
    seed: int,
    augmentation_mode: str = "clean",
    severity_min: float = 0.0,
    severity_max: float = 0.8,
) -> PipelineTransform:
    if regime == "clean":
        return PipelineTransform(input_size=input_size)
    if augmentation_mode not in ABLATION_GROUPS:
        raise ValueError(f"Unsupported augmentation mode '{augmentation_mode}'.")
    return PipelineTransform(
        input_size=input_size,
        image_transform=DomainRandomizationTransform(
            severity=None,
            severity_min=severity_min,
            severity_max=severity_max,
            mode=augmentation_mode,
            seed=seed,
        ),
    )


def build_eval_pipeline(*, input_size: int) -> PipelineTransform:
    return PipelineTransform(input_size=input_size)
