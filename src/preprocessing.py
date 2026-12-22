from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageOps
import torch
from torchvision.transforms import functional as TF

from src.config import IMAGENET_MEAN, IMAGENET_STD


def ensure_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        background = Image.new("RGBA", image.size, (0, 0, 0, 255))
        return Image.alpha_composite(background, image).convert("RGB")
    return image.convert("RGB")


def resize_rgb_image(image: Image.Image, input_size: int) -> Image.Image:
    rgb = ensure_rgb(image)
    return ImageOps.pad(
        rgb,
        (input_size, input_size),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )


def pil_to_normalized_tensor(image: Image.Image, input_size: int) -> torch.Tensor:
    resized = resize_rgb_image(image, input_size=input_size)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def denormalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    mean_tensor = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    std_tensor = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    return tensor * std_tensor + mean_tensor


@dataclass
class TensorPreprocess:
    input_size: int

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return pil_to_normalized_tensor(image, input_size=self.input_size)
