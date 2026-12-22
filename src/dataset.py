from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import EuroSAT, FakeData, GTSRB

from src.config import DATASET_SPECS


class TransformDataset(Dataset):
    def __init__(self, dataset: Dataset, transform=None) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        if isinstance(image, torch.Tensor):
            image = tensor_to_pil_image(image)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


@dataclass(frozen=True)
class DatasetSplits:
    train: Dataset
    val: Dataset
    test: Dataset
    class_names: tuple[str, ...]
    num_classes: int


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: tuple[str, ...]
    num_classes: int


def tensor_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu()
    if tensor.ndim != 3:
        raise ValueError("Expected image tensor with shape (C, H, W).")
    array = tensor.permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).numpy()
    return Image.fromarray(array, mode="RGB")


def limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


def _split_lengths(total: int, fractions: tuple[float, ...]) -> tuple[int, ...]:
    lengths = [int(total * fraction) for fraction in fractions[:-1]]
    lengths.append(total - sum(lengths))
    return tuple(lengths)


def _build_fake_dataset(dataset_name: str, *, split: str) -> Dataset:
    spec = DATASET_SPECS[dataset_name]
    if spec.split_strategy == "official_test":
        size = spec.fake_train_pool_size if split == "train" else int(spec.fake_test_size or 0)
        return FakeData(size=size, image_size=(3, spec.input_size, spec.input_size), num_classes=spec.num_classes)
    return FakeData(
        size=spec.fake_train_pool_size,
        image_size=(3, spec.input_size, spec.input_size),
        num_classes=spec.num_classes,
    )


def _build_real_dataset(dataset_name: str, data_dir: Path, *, split: str, download: bool) -> Dataset:
    if dataset_name == "gtsrb":
        return GTSRB(root=data_dir, split=split, download=download)
    if dataset_name == "eurosat":
        return EuroSAT(root=data_dir, download=download)
    raise ValueError(f"Unsupported dataset '{dataset_name}'.")


def build_raw_dataset_splits(
    dataset_name: str,
    *,
    data_dir: Path,
    seed: int,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
    use_fake_data: bool = False,
    download: bool = True,
) -> DatasetSplits:
    spec = DATASET_SPECS[dataset_name]
    generator = torch.Generator().manual_seed(seed)

    if spec.split_strategy == "official_test":
        train_pool = (
            _build_fake_dataset(dataset_name, split="train")
            if use_fake_data
            else _build_real_dataset(dataset_name, data_dir, split="train", download=download)
        )
        test_dataset = (
            _build_fake_dataset(dataset_name, split="test")
            if use_fake_data
            else _build_real_dataset(dataset_name, data_dir, split="test", download=download)
        )
        val_length = max(1, int(round(len(train_pool) * spec.val_fraction)))
        train_length = len(train_pool) - val_length
        train_dataset, val_dataset = random_split(train_pool, [train_length, val_length], generator=generator)
    else:
        full_dataset = (
            _build_fake_dataset(dataset_name, split="all")
            if use_fake_data
            else _build_real_dataset(dataset_name, data_dir, split="all", download=download)
        )
        train_length, val_length, test_length = _split_lengths(
            len(full_dataset),
            (spec.train_fraction, spec.val_fraction, spec.test_fraction),
        )
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset,
            [train_length, val_length, test_length],
            generator=generator,
        )

    return DatasetSplits(
        train=limit_dataset(train_dataset, train_limit),
        val=limit_dataset(val_dataset, val_limit),
        test=limit_dataset(test_dataset, test_limit),
        class_names=spec.class_names,
        num_classes=spec.num_classes,
    )


def create_dataloaders(
    dataset_name: str,
    *,
    data_dir: Path,
    batch_size: int,
    seed: int,
    train_transform,
    eval_transform,
    val_transform=None,
    num_workers: int = 0,
    train_limit: int | None = None,
    val_limit: int | None = None,
    test_limit: int | None = None,
    use_fake_data: bool = False,
    download: bool = True,
) -> DataLoaders:
    splits = build_raw_dataset_splits(
        dataset_name,
        data_dir=data_dir,
        seed=seed,
        train_limit=train_limit,
        val_limit=val_limit,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
    )
    loader_generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {"num_workers": num_workers}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoaders(
        train=DataLoader(
            TransformDataset(splits.train, transform=train_transform),
            batch_size=batch_size,
            shuffle=True,
            generator=loader_generator,
            **loader_kwargs,
        ),
        val=DataLoader(
            TransformDataset(splits.val, transform=val_transform or eval_transform),
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        ),
        test=DataLoader(
            TransformDataset(splits.test, transform=eval_transform),
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        ),
        class_names=splits.class_names,
        num_classes=splits.num_classes,
    )
