from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.augmentations import apply_style_randomization
from src.config import CHECKPOINT_DIR, DATA_DIR, DEFAULT_SEED, RESULTS_DIR
from src.dataset import build_raw_dataset_splits, tensor_to_pil_image
from src.evaluation_utils import humanize_model_name, load_model_from_checkpoint
from src.pipelines import build_eval_pipeline
from src.preprocessing import ensure_rgb, resize_rgb_image
from src.utils import ensure_dir


@dataclass
class LoadedInferenceModel:
    label: str
    dataset_name: str
    model_name: str
    regime: str
    class_names: tuple[str, ...]
    input_size: int
    model: nn.Module
    device: torch.device
    checkpoint_path: Path


def _build_display_label(config: dict[str, object]) -> str:
    return f"{humanize_model_name(str(config['model_name']))} ({config['regime']}, seed {config['seed']})"


def load_inference_models(checkpoint_paths: list[Path], device: torch.device | None = None) -> dict[str, LoadedInferenceModel]:
    resolved_device = device or torch.device("cpu")
    loaded: dict[str, LoadedInferenceModel] = {}
    for checkpoint_path in checkpoint_paths:
        model, checkpoint = load_model_from_checkpoint(checkpoint_path, resolved_device)
        config = checkpoint["config"]
        label = _build_display_label(config)
        if label in loaded:
            label = f"{label} [{checkpoint_path.stem}]"
        loaded[label] = LoadedInferenceModel(
            label=label,
            dataset_name=str(config["dataset_name"]),
            model_name=str(config["model_name"]),
            regime=str(config["regime"]),
            class_names=tuple(config["class_names"]),
            input_size=int(config["input_size"]),
            model=model,
            device=resolved_device,
            checkpoint_path=checkpoint_path,
        )
    return loaded


def select_default_demo_checkpoints(
    *,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    summary_path = results_dir / "gtsrb" / "evaluation_summary.json"
    desired_pairs = [
        ("small_cnn", "clean"),
        ("deep_cnn", "randomized"),
        ("resnet18", "randomized"),
    ]
    if summary_path.exists():
        payload = json.loads(summary_path.read_text())
        runs = payload.get("runs", [])
        selected: list[Path] = []
        for model_name, regime in desired_pairs:
            matches = [
                run
                for run in runs
                if run.get("model") == model_name and run.get("regime") == regime and run.get("checkpoint_path")
            ]
            if not matches:
                continue
            best_run = max(matches, key=lambda run: (float(run["mean_corruption_accuracy"]), float(run["clean_accuracy"])))
            checkpoint_path = Path(str(best_run["checkpoint_path"]))
            if checkpoint_path.exists() and checkpoint_path not in selected:
                selected.append(checkpoint_path)
        if selected:
            return selected
    return sorted(checkpoint_dir.glob("gtsrb_*_best.pt"))


def export_demo_examples(
    *,
    output_dir: Path,
    dataset_name: str = "gtsrb",
    data_dir: Path = DATA_DIR,
    seed: int = DEFAULT_SEED,
    count: int = 6,
    use_fake_data: bool = False,
    download: bool = True,
) -> list[Path]:
    ensure_dir(output_dir)
    existing = sorted(output_dir.glob("example_*.png"))
    if len(existing) >= count:
        return existing[:count]

    splits = build_raw_dataset_splits(
        dataset_name,
        data_dir=data_dir,
        seed=seed,
        test_limit=count,
        use_fake_data=use_fake_data,
        download=download,
    )
    paths: list[Path] = []
    for index in range(min(count, len(splits.test))):
        image, _ = splits.test[index]
        if isinstance(image, torch.Tensor):
            image = tensor_to_pil_image(image)
        path = output_dir / f"example_{index + 1:02d}.png"
        image.convert("RGB").save(path)
        paths.append(path)
    return paths


def is_blank_image(image: Image.Image | None) -> bool:
    if image is None:
        return True
    array = np.asarray(ensure_rgb(image), dtype=np.float32) / 255.0
    return float(array.std()) < 0.01 and float(array.max() - array.min()) < 0.05


def normalize_uploaded_image(image: Image.Image, input_size: int) -> Image.Image:
    return resize_rgb_image(ensure_rgb(image), input_size=input_size)


def apply_demo_severity(image: Image.Image, *, input_size: int, severity: float, seed: int = 4107) -> Image.Image:
    normalized = normalize_uploaded_image(image, input_size=input_size)
    if severity <= 0:
        return normalized
    return apply_style_randomization(
        normalized,
        severity=severity,
        rng=np.random.default_rng(seed),
        geometric=True,
        photometric=True,
        sensor=True,
    )


def predict_with_model(loaded: LoadedInferenceModel, *, image: Image.Image) -> tuple[str, dict[str, float]]:
    transform = build_eval_pipeline(input_size=loaded.input_size)
    inputs = transform(image).unsqueeze(0).to(loaded.device)
    loaded.model.eval()
    with torch.no_grad():
        logits = loaded.model(inputs)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()
    top_indices = torch.topk(probabilities, k=min(3, len(loaded.class_names))).indices.tolist()
    top_predictions = {loaded.class_names[index]: float(probabilities[index]) for index in top_indices}
    predicted_label = loaded.class_names[int(probabilities.argmax().item())]
    return predicted_label, top_predictions


def run_demo_inference(
    models: dict[str, LoadedInferenceModel],
    *,
    upload_image: Image.Image | None,
    selected_model: str,
    severity: float,
    seed: int = 4107,
) -> tuple[Image.Image | None, str, dict[str, float] | None]:
    if upload_image is None or is_blank_image(upload_image):
        return None, "Upload a road sign image to run inference.", None

    loaded = models[selected_model]
    preview = apply_demo_severity(upload_image, input_size=loaded.input_size, severity=severity, seed=seed)
    predicted_label, top_predictions = predict_with_model(loaded, image=preview)
    return preview, f"Predicted class: {predicted_label}", top_predictions
