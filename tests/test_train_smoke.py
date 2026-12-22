from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize("dataset_name", ["gtsrb", "eurosat"])
@pytest.mark.parametrize("model_name", ["small_cnn", "deep_cnn", "resnet18"])
@pytest.mark.parametrize("regime", ["clean", "randomized"])
def test_train_cli_smoke(tmp_path, dataset_name, model_name, regime):
    run_name = f"{dataset_name}_{model_name}_{regime}_seed4107"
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
        str(tmp_path / "results"),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "checkpoints" / f"{run_name}_best.pt").exists()
    assert (tmp_path / "results" / f"{run_name}_summary.json").exists()
