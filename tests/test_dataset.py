from __future__ import annotations

import torch

from src.config import DATASET_SPECS
from src.dataset import build_raw_dataset_splits, create_dataloaders
from src.evaluation_utils import ensure_corruption_benchmark
from src.pipelines import build_eval_pipeline, build_train_pipeline


def _expected_fake_lengths(dataset_name: str) -> tuple[int, int, int]:
    spec = DATASET_SPECS[dataset_name]
    if spec.split_strategy == "official_test":
        val_length = max(1, int(round(spec.fake_train_pool_size * spec.val_fraction)))
        train_length = spec.fake_train_pool_size - val_length
        test_length = int(spec.fake_test_size or 0)
        return train_length, val_length, test_length
    train_length = int(spec.fake_train_pool_size * spec.train_fraction)
    val_length = int(spec.fake_train_pool_size * spec.val_fraction)
    test_length = spec.fake_train_pool_size - train_length - val_length
    return train_length, val_length, test_length


@torch.no_grad()
def test_dataset_split_sizes_and_class_counts(tmp_path):
    for dataset_name, spec in DATASET_SPECS.items():
        splits = build_raw_dataset_splits(
            dataset_name,
            data_dir=tmp_path,
            seed=4107,
            use_fake_data=True,
            download=False,
        )
        expected_lengths = _expected_fake_lengths(dataset_name)
        assert len(splits.train) == expected_lengths[0]
        assert len(splits.val) == expected_lengths[1]
        assert len(splits.test) == expected_lengths[2]
        assert splits.num_classes == spec.num_classes
        assert len(splits.class_names) == spec.num_classes


def test_dataset_loader_outputs_rgb_tensors(tmp_path):
    for dataset_name, spec in DATASET_SPECS.items():
        loaders = create_dataloaders(
            dataset_name,
            data_dir=tmp_path,
            batch_size=4,
            seed=4107,
            train_transform=build_train_pipeline(
                input_size=spec.input_size,
                regime="clean",
                seed=4107,
            ),
            eval_transform=build_eval_pipeline(input_size=spec.input_size),
            train_limit=8,
            val_limit=4,
            test_limit=4,
            use_fake_data=True,
            download=False,
        )
        inputs, labels = next(iter(loaders.train))
        assert inputs.shape == (4, 3, spec.input_size, spec.input_size)
        assert labels.min().item() >= 0
        assert labels.max().item() < spec.num_classes


def test_corruption_benchmark_is_deterministic(tmp_path):
    path_a = ensure_corruption_benchmark(
        dataset_name="gtsrb",
        data_dir=tmp_path,
        severity=0.4,
        seed=4107,
        use_fake_data=True,
        download=False,
        test_limit=8,
    )
    path_b = ensure_corruption_benchmark(
        dataset_name="gtsrb",
        data_dir=tmp_path,
        severity=0.4,
        seed=4107,
        use_fake_data=True,
        download=False,
        test_limit=8,
    )
    payload_a = torch.load(path_a, map_location="cpu", weights_only=False)
    payload_b = torch.load(path_b, map_location="cpu", weights_only=False)
    assert torch.equal(payload_a["images"], payload_b["images"])
    assert torch.equal(payload_a["labels"], payload_b["labels"])
