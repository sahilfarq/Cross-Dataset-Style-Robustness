from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import torch

from src.config import RESULTS_DIR
from src.inference import export_demo_examples, load_inference_models, run_demo_inference, select_default_demo_checkpoints


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = RESULTS_DIR / "gtsrb" / "demo_verification.json"


def main() -> None:
    checkpoint_paths = select_default_demo_checkpoints()
    if len(checkpoint_paths) < 3:
        raise FileNotFoundError("Expected at least 3 default GTSRB checkpoints for the demo.")

    models = load_inference_models(checkpoint_paths, device=torch.device("cpu"))
    selected_pairs = {(loaded.model_name, loaded.regime) for loaded in models.values()}
    expected_pairs = {
        ("small_cnn", "clean"),
        ("deep_cnn", "randomized"),
        ("resnet18", "randomized"),
    }
    missing_pairs = sorted(expected_pairs - selected_pairs)
    if missing_pairs:
        raise ValueError(f"Demo checkpoint selection is missing expected configurations: {missing_pairs}")

    example_paths = export_demo_examples(output_dir=RESULTS_DIR / "gtsrb" / "demo_examples")
    if not example_paths:
        raise FileNotFoundError("No demo examples were exported.")

    image = Image.open(example_paths[0]).convert("RGB")
    predictions: list[dict[str, object]] = []
    for label in sorted(models.keys()):
        for severity in (0.0, 0.8):
            preview, prediction, probabilities = run_demo_inference(
                models,
                upload_image=image,
                selected_model=label,
                severity=severity,
            )
            if preview is None or probabilities is None:
                raise RuntimeError(f"Demo inference failed for {label} at severity {severity}.")
            predictions.append(
                {
                    "model_label": label,
                    "severity": severity,
                    "prediction": prediction,
                    "top_probabilities": probabilities,
                }
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "checkpoint_paths": [str(path) for path in checkpoint_paths],
                "selected_pairs": sorted([list(pair) for pair in selected_pairs]),
                "example_paths": [str(path) for path in example_paths],
                "predictions": predictions,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved demo verification to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
