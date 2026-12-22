from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize("dataset_name", ["gtsrb", "eurosat"])
def test_evaluate_cli_smoke(tmp_path, dataset_name):
    checkpoints = []
    for model_name, regime in [("small_cnn", "clean"), ("deep_cnn", "randomized")]:
        command = [
            sys.executable,
            "-m",
            "src.train",
            "--dataset",
            dataset_name,
            "--model",
            model_name,
            "--regime",
            regime,
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--train-limit",
            "16",
            "--val-limit",
            "8",
            "--test-limit",
            "8",
            "--use-fake-data",
            "--skip-download",
            "--no-pretrained",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--output-dir",
            str(tmp_path / "training"),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
        checkpoints.append(str(tmp_path / "checkpoints" / f"{dataset_name}_{model_name}_{regime}_seed4107_best.pt"))

    evaluate = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "--dataset",
            dataset_name,
            "--checkpoints",
            *checkpoints,
            "--output-dir",
            str(tmp_path / "eval"),
            "--data-dir",
            str(tmp_path / "data"),
            "--batch-size",
            "8",
            "--test-limit",
            "8",
            "--use-fake-data",
            "--skip-download",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert evaluate.returncode == 0, evaluate.stderr
    dataset_dir = tmp_path / "eval" / dataset_name
    assert (dataset_dir / "evaluation_summary.json").exists()
    assert (dataset_dir / "dataset_model_summary.csv").exists()
    assert (dataset_dir / "ranking_table.csv").exists()
    assert (dataset_dir / "qualitative_clean_examples.png").exists()
    assert (dataset_dir / "qualitative_severity_0.8_examples.png").exists()
