from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize("dataset_name", ["gtsrb", "eurosat"])
def test_ablation_cli_smoke(tmp_path, dataset_name):
    command = [
        sys.executable,
        "-m",
        "src.ablation",
        "--dataset",
        dataset_name,
        "--model",
        "deep_cnn",
        "--modes",
        "geometric",
        "full",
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
        "--data-dir",
        str(tmp_path / "data"),
        "--checkpoint-dir",
        str(tmp_path / "checkpoints"),
        "--output-dir",
        str(tmp_path / "ablation"),
        "--use-fake-data",
        "--skip-download",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    dataset_dir = tmp_path / "ablation" / dataset_name
    assert (dataset_dir / "ablation_summary.json").exists()
    assert (dataset_dir / "ablation_metrics.csv").exists()
