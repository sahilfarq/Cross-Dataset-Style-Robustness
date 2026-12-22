from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.config import DATASET_SPECS
from src.inference import (
    LoadedInferenceModel,
    apply_demo_severity,
    export_demo_examples,
    normalize_uploaded_image,
    predict_with_model,
    run_demo_inference,
    select_default_demo_checkpoints,
)
from src.models import create_model


def _blank_image(size=(96, 96)) -> Image.Image:
    return Image.fromarray(np.zeros((size[0], size[1], 3), dtype=np.uint8), mode="RGB")


def _nonsquare_sign() -> Image.Image:
    canvas = np.zeros((60, 120, 3), dtype=np.uint8)
    canvas[10:50, 35:85, 0] = 255
    canvas[14:46, 39:81, 1] = 120
    return Image.fromarray(canvas, mode="RGB")


def _loaded_model() -> LoadedInferenceModel:
    spec = DATASET_SPECS["gtsrb"]
    return LoadedInferenceModel(
        label="demo",
        dataset_name="gtsrb",
        model_name="small_cnn",
        regime="clean",
        class_names=spec.class_names,
        input_size=spec.input_size,
        model=create_model("small_cnn", num_classes=spec.num_classes),
        device=torch.device("cpu"),
        checkpoint_path=Path("demo.pt"),
    )


def test_blank_upload_handling():
    preview, message, scores = run_demo_inference(
        models={"demo": _loaded_model()},
        upload_image=None,
        selected_model="demo",
        severity=0.0,
    )
    assert preview is None
    assert "Upload a road sign image" in message
    assert scores is None


def test_non_square_image_is_normalized_to_input_size():
    normalized = normalize_uploaded_image(_nonsquare_sign(), input_size=DATASET_SPECS["gtsrb"].input_size)
    assert normalized.size == (96, 96)


def test_severity_slider_changes_preview_image():
    base = _nonsquare_sign()
    clean = apply_demo_severity(base, input_size=96, severity=0.0)
    corrupted = apply_demo_severity(base, input_size=96, severity=0.6)
    assert not np.array_equal(np.asarray(clean), np.asarray(corrupted))


def test_demo_prediction_matches_direct_pipeline():
    loaded = _loaded_model()
    image = _nonsquare_sign()
    preview = apply_demo_severity(image, input_size=loaded.input_size, severity=0.0)
    direct_label, direct_scores = predict_with_model(loaded, image=preview)
    _, message, demo_scores = run_demo_inference(
        models={"demo": loaded},
        upload_image=image,
        selected_model="demo",
        severity=0.0,
    )
    assert direct_label in message
    assert demo_scores is not None
    assert max(direct_scores, key=direct_scores.get) == max(demo_scores, key=demo_scores.get)


def test_default_demo_checkpoints_prefer_evaluation_summary(tmp_path):
    checkpoint_paths = []
    for name in [
        "gtsrb_small_cnn_clean_seed4107_best.pt",
        "gtsrb_deep_cnn_randomized_seed4108_best.pt",
        "gtsrb_resnet18_randomized_seed4109_best.pt",
    ]:
        path = tmp_path / "checkpoints" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        checkpoint_paths.append(path)

    summary_path = tmp_path / "results" / "gtsrb" / "evaluation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "model": "small_cnn",
                        "regime": "clean",
                        "clean_accuracy": 0.8,
                        "mean_corruption_accuracy": 0.5,
                        "checkpoint_path": str(checkpoint_paths[0]),
                    },
                    {
                        "model": "deep_cnn",
                        "regime": "randomized",
                        "clean_accuracy": 0.85,
                        "mean_corruption_accuracy": 0.7,
                        "checkpoint_path": str(checkpoint_paths[1]),
                    },
                    {
                        "model": "resnet18",
                        "regime": "randomized",
                        "clean_accuracy": 0.9,
                        "mean_corruption_accuracy": 0.75,
                        "checkpoint_path": str(checkpoint_paths[2]),
                    },
                ]
            }
        )
    )

    selected = select_default_demo_checkpoints(
        checkpoint_dir=tmp_path / "checkpoints",
        results_dir=tmp_path / "results",
    )
    assert selected == checkpoint_paths


def test_export_demo_examples_creates_example_images(tmp_path):
    example_paths = export_demo_examples(
        output_dir=tmp_path / "examples",
        dataset_name="gtsrb",
        data_dir=tmp_path / "data",
        count=3,
        use_fake_data=True,
        download=False,
    )
    assert len(example_paths) == 3
    assert all(path.exists() for path in example_paths)
