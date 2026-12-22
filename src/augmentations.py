from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from src.preprocessing import ensure_rgb


ABLATION_GROUPS = {
    "clean": (False, False, False),
    "geometric": (True, False, False),
    "photometric": (False, True, False),
    "sensor": (False, False, True),
    "full": (True, True, True),
}


def clamp_severity(severity: float) -> float:
    return max(0.0, min(0.8, float(severity)))


def sample_uniform_severity(rng: np.random.Generator, minimum: float = 0.0, maximum: float = 0.8) -> float:
    return float(rng.uniform(clamp_severity(minimum), clamp_severity(maximum)))


def build_group_flags(mode: str) -> tuple[bool, bool, bool]:
    if mode not in ABLATION_GROUPS:
        raise ValueError(f"Unsupported augmentation mode '{mode}'.")
    return ABLATION_GROUPS[mode]


def _mean_fill(image: Image.Image) -> tuple[int, int, int]:
    array = np.asarray(image, dtype=np.float32)
    means = array.mean(axis=(0, 1))
    return tuple(int(value) for value in means.tolist())


def _apply_geometric(image: Image.Image, severity: float, rng: np.random.Generator) -> Image.Image:
    max_translate = int(round(image.size[0] * 0.08 * severity))
    angle = float(rng.uniform(-18.0, 18.0) * severity)
    translate = (
        int(rng.integers(-max_translate, max_translate + 1)),
        int(rng.integers(-max_translate, max_translate + 1)),
    )
    scale = float(1.0 + rng.uniform(-0.18, 0.18) * severity)
    return TF.affine(
        image,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=[0.0, 0.0],
        fill=_mean_fill(image),
    )


def _apply_photometric(image: Image.Image, severity: float, rng: np.random.Generator) -> Image.Image:
    adjusted = image
    brightness = 1.0 + float(rng.uniform(-0.45, 0.45) * severity)
    contrast = 1.0 + float(rng.uniform(-0.55, 0.55) * severity)
    saturation = 1.0 + float(rng.uniform(-0.4, 0.4) * severity)
    hue = float(rng.uniform(-0.06, 0.06) * severity)
    adjusted = TF.adjust_brightness(adjusted, brightness)
    adjusted = TF.adjust_contrast(adjusted, contrast)
    adjusted = TF.adjust_saturation(adjusted, saturation)
    adjusted = TF.adjust_hue(adjusted, hue)

    tensor = TF.to_tensor(adjusted)
    sigma = max(0.05, 1.8 * severity)
    kernel_size = 3 if severity < 0.5 else 5
    tensor = TF.gaussian_blur(tensor, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])
    noise_std = 0.10 * severity
    noise = torch.from_numpy(rng.normal(0.0, noise_std, size=tensor.shape)).to(dtype=tensor.dtype)
    tensor = (tensor + noise).clamp(0.0, 1.0)

    temperature_shift = float(rng.uniform(-0.25, 0.25) * severity)
    tensor[0] = (tensor[0] * (1.0 + temperature_shift)).clamp(0.0, 1.0)
    tensor[2] = (tensor[2] * (1.0 - temperature_shift)).clamp(0.0, 1.0)
    return TF.to_pil_image(tensor)


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return ensure_rgb(Image.open(buffer))


def _apply_sensor(image: Image.Image, severity: float, rng: np.random.Generator) -> Image.Image:
    del rng  # kept in the signature for parity with other augmentation groups
    low_size = max(24, int(round(image.size[0] * (1.0 - 0.55 * severity))))
    reduced = image.resize((low_size, low_size), Image.Resampling.BILINEAR)
    restored = reduced.resize(image.size, Image.Resampling.BILINEAR)
    quality = int(round(95 - 70 * severity))
    return _jpeg_roundtrip(restored, quality=max(20, quality))


def apply_style_randomization(
    image: Image.Image,
    *,
    severity: float,
    rng: np.random.Generator,
    geometric: bool = True,
    photometric: bool = True,
    sensor: bool = True,
) -> Image.Image:
    severity = clamp_severity(severity)
    output = ensure_rgb(image)
    if geometric:
        output = _apply_geometric(output, severity, rng)
    if photometric:
        output = _apply_photometric(output, severity, rng)
    if sensor:
        output = _apply_sensor(output, severity, rng)
    return ensure_rgb(output)


@dataclass
class DomainRandomizationTransform:
    severity: float | None = None
    severity_min: float = 0.0
    severity_max: float = 0.8
    mode: str = "full"
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.geometric, self.photometric, self.sensor = build_group_flags(self.mode)

    def __call__(self, image: Image.Image) -> Image.Image:
        severity = self.severity
        if severity is None:
            severity = sample_uniform_severity(self.rng, self.severity_min, self.severity_max)
        return apply_style_randomization(
            image,
            severity=severity,
            rng=self.rng,
            geometric=self.geometric,
            photometric=self.photometric,
            sensor=self.sensor,
        )
