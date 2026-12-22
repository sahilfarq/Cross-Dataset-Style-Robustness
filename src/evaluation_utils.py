from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.augmentations import apply_style_randomization
from src.config import CORRUPTION_SEVERITIES, DATASET_SPECS, DEFAULT_SEED
from src.dataset import TransformDataset, build_raw_dataset_splits, tensor_to_pil_image
from src.models import create_model
from src.pipelines import build_eval_pipeline
from src.utils import ensure_dir


@dataclass
class StoredImageDataset(Dataset):
    images: torch.Tensor
    labels: torch.Tensor
    transform: object

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index].cpu().numpy(), mode="RGB")
        return self.transform(image), int(self.labels[index])


def humanize_model_name(model_name: str) -> str:
    mapping = {
        "small_cnn": "Small CNN",
        "deep_cnn": "Deep CNN",
        "resnet18": "ResNet-18",
    }
    return mapping.get(model_name, model_name)


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = create_model(
        str(checkpoint["model_name"]),
        num_classes=int(config["num_classes"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def build_clean_test_loader(
    *,
    dataset_name: str,
    data_dir: Path,
    input_size: int,
    seed: int,
    batch_size: int,
    num_workers: int,
    test_limit: int | None,
    use_fake_data: bool,
    download: bool,
) -> DataLoader:
    splits = build_raw_dataset_splits(
        dataset_name,
        data_dir=data_dir,
        seed=seed,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
    )
    return DataLoader(
        TransformDataset(splits.test, transform=build_eval_pipeline(input_size=input_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def corruption_cache_path(
    *,
    dataset_name: str,
    data_dir: Path,
    severity: float,
    use_fake_data: bool,
    test_limit: int | None,
) -> Path:
    data_kind = "fake" if use_fake_data else "real"
    limit_suffix = f"_n{test_limit}" if test_limit is not None else ""
    return data_dir / "corruptions" / f"{dataset_name}_{data_kind}_s{severity:.1f}{limit_suffix}.pt"


def ensure_corruption_benchmark(
    *,
    dataset_name: str,
    data_dir: Path,
    severity: float,
    seed: int = DEFAULT_SEED,
    use_fake_data: bool = False,
    download: bool = True,
    test_limit: int | None = None,
) -> Path:
    path = corruption_cache_path(
        dataset_name=dataset_name,
        data_dir=data_dir,
        severity=severity,
        use_fake_data=use_fake_data,
        test_limit=test_limit,
    )
    if path.exists():
        return path

    splits = build_raw_dataset_splits(
        dataset_name,
        data_dir=data_dir,
        seed=seed,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
    )
    ensure_dir(path.parent)
    images: list[torch.Tensor] = []
    labels: list[int] = []

    for index in range(len(splits.test)):
        image, label = splits.test[index]
        if isinstance(image, torch.Tensor):
            image = tensor_to_pil_image(image)
        rng = np.random.default_rng(seed + index + int(round(severity * 1000)))
        corrupted = apply_style_randomization(
            image,
            severity=severity,
            rng=rng,
            geometric=True,
            photometric=True,
            sensor=True,
        )
        images.append(torch.from_numpy(np.asarray(corrupted, dtype=np.uint8).copy()))
        labels.append(int(label))

    payload = {
        "dataset_name": dataset_name,
        "images": torch.stack(images),
        "labels": torch.tensor(labels, dtype=torch.long),
        "severity": float(severity),
        "seed": int(seed),
    }
    torch.save(payload, path)
    return path


def build_corruption_loader(
    *,
    benchmark_path: Path,
    input_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, torch.Tensor, torch.Tensor]:
    payload = torch.load(benchmark_path, map_location="cpu", weights_only=False)
    dataset = StoredImageDataset(
        images=payload["images"],
        labels=payload["labels"],
        transform=build_eval_pipeline(input_size=input_size),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader, payload["images"], payload["labels"]


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    num_classes: int,
) -> dict[str, object]:
    total_loss = 0.0
    total_samples = 0
    predictions: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    confidences: list[torch.Tensor] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        loss = criterion(logits, targets)

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        predictions.append(logits.argmax(dim=1).cpu())
        labels.append(targets.cpu())
        confidences.append(probabilities.max(dim=1).values.cpu())

    prediction_tensor = torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)
    label_tensor = torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)
    confidence_tensor = torch.cat(confidences) if confidences else torch.empty(0, dtype=torch.float32)
    confusion = compute_confusion_matrix(label_tensor, prediction_tensor, num_classes=num_classes)
    accuracy = float((prediction_tensor == label_tensor).float().mean().item()) if len(label_tensor) else 0.0
    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": accuracy,
        "macro_f1": compute_macro_f1(confusion),
        "confusion_matrix": confusion,
        "predictions": prediction_tensor,
        "labels": label_tensor,
        "confidences": confidence_tensor,
    }


def compute_confusion_matrix(labels: torch.Tensor, predictions: torch.Tensor, *, num_classes: int) -> torch.Tensor:
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for truth, predicted in zip(labels.tolist(), predictions.tolist()):
        matrix[truth, predicted] += 1
    return matrix


def compute_macro_f1(confusion: torch.Tensor) -> float:
    scores = []
    for index in range(confusion.shape[0]):
        tp = float(confusion[index, index].item())
        fp = float(confusion[:, index].sum().item() - tp)
        fn = float(confusion[index, :].sum().item() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(sum(scores) / len(scores))


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    dataset_name: str,
    data_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int = DEFAULT_SEED,
    severities: tuple[float, ...] = CORRUPTION_SEVERITIES,
    use_fake_data: bool = False,
    download: bool = True,
    test_limit: int | None = None,
) -> dict[str, object]:
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    if str(config["dataset_name"]) != dataset_name:
        raise ValueError(f"Checkpoint {checkpoint_path} belongs to dataset '{config['dataset_name']}', not '{dataset_name}'.")

    criterion = nn.CrossEntropyLoss()
    input_size = int(config["input_size"])
    num_classes = int(config["num_classes"])
    clean_loader = build_clean_test_loader(
        dataset_name=dataset_name,
        data_dir=data_dir,
        input_size=input_size,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
    )
    clean = evaluate_loader(model, clean_loader, criterion, device, num_classes=num_classes)
    corruptions: dict[str, dict[str, object]] = {}

    for severity in severities:
        benchmark_path = ensure_corruption_benchmark(
            dataset_name=dataset_name,
            data_dir=data_dir,
            severity=severity,
            seed=seed,
            use_fake_data=use_fake_data,
            download=download,
            test_limit=test_limit,
        )
        loader, raw_images, raw_labels = build_corruption_loader(
            benchmark_path=benchmark_path,
            input_size=input_size,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        result = evaluate_loader(model, loader, criterion, device, num_classes=num_classes)
        corruptions[f"{severity:.1f}"] = result

    mean_corruption_accuracy = float(mean(details["accuracy"] for details in corruptions.values())) if corruptions else 0.0
    return {
        "run_name": str(config["run_name"]),
        "dataset_name": dataset_name,
        "model_name": str(config["model_name"]),
        "regime": str(config["regime"]),
        "seed": int(config["seed"]),
        "class_names": tuple(config["class_names"]),
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(Path(str(config["output_dir"])) / f"{config['run_name']}_history.csv"),
        "clean": clean,
        "corruptions": corruptions,
        "mean_corruption_accuracy": mean_corruption_accuracy,
        "robustness_drop": float(clean["accuracy"] - mean_corruption_accuracy),
    }


def _select_example_indices(
    *,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    confidences: torch.Tensor,
    num_examples: int,
) -> tuple[list[int], list[int]]:
    correct = [index for index, (label, prediction) in enumerate(zip(labels.tolist(), predictions.tolist())) if label == prediction]
    incorrect = [index for index, (label, prediction) in enumerate(zip(labels.tolist(), predictions.tolist())) if label != prediction]
    correct = sorted(correct, key=lambda index: (-float(confidences[index].item()), index))[:num_examples]
    incorrect = sorted(incorrect, key=lambda index: (-float(confidences[index].item()), index))[:num_examples]
    return correct, incorrect


def _raw_image_from_sample(sample: Any) -> np.ndarray:
    if isinstance(sample, torch.Tensor):
        return np.asarray(tensor_to_pil_image(sample), dtype=np.uint8)
    if isinstance(sample, Image.Image):
        return np.asarray(sample.convert("RGB"), dtype=np.uint8)
    raise TypeError(f"Unsupported sample type: {type(sample)!r}")


def _build_example_payload(
    *,
    indices: list[int],
    labels: torch.Tensor,
    predictions: torch.Tensor,
    confidences: torch.Tensor,
    class_names: tuple[str, ...],
    image_lookup,
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for index in indices:
        examples.append(
            {
                "image": image_lookup(index),
                "true_label": class_names[int(labels[index].item())],
                "predicted_label": class_names[int(predictions[index].item())],
                "confidence": float(confidences[index].item()),
            }
        )
    return examples


def _render_qualitative_grid(
    *,
    title: str,
    correct_examples: list[dict[str, object]],
    incorrect_examples: list[dict[str, object]],
    path: Path,
    num_examples_per_group: int,
) -> None:
    ensure_dir(path.parent)
    figure, axes = plt.subplots(2, num_examples_per_group, figsize=(3.2 * num_examples_per_group, 6.0))
    figure.suptitle(title, fontsize=12)
    row_titles = [("Correct", correct_examples), ("Incorrect", incorrect_examples)]

    for row_index, (row_title, examples) in enumerate(row_titles):
        for column_index in range(num_examples_per_group):
            axis = axes[row_index][column_index]
            axis.axis("off")
            if column_index == 0:
                axis.set_ylabel(row_title, fontsize=11)
            if column_index >= len(examples):
                axis.text(0.5, 0.5, "No example", ha="center", va="center", fontsize=10)
                continue
            example = examples[column_index]
            axis.imshow(example["image"])
            axis.set_title(
                f"T: {example['true_label']}\nP: {example['predicted_label']}\nConf: {example['confidence']:.2f}",
                fontsize=8,
            )

    figure.tight_layout()
    figure.subplots_adjust(top=0.84)
    figure.savefig(path)
    plt.close(figure)


def save_qualitative_examples_for_best_run(
    *,
    detailed_results: list[dict[str, object]],
    dataset_name: str,
    data_dir: Path,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    severity: float,
    use_fake_data: bool,
    download: bool,
    test_limit: int | None,
    num_examples_per_group: int = 4,
) -> dict[str, object] | None:
    if not detailed_results:
        return None

    best_result = max(
        detailed_results,
        key=lambda result: (float(result["mean_corruption_accuracy"]), float(result["clean"]["accuracy"]), -int(result["seed"])),
    )
    class_names = tuple(best_result["class_names"])
    severity_key = f"{severity:.1f}"

    clean_correct, clean_incorrect = _select_example_indices(
        labels=best_result["clean"]["labels"],
        predictions=best_result["clean"]["predictions"],
        confidences=best_result["clean"]["confidences"],
        num_examples=num_examples_per_group,
    )
    raw_splits = build_raw_dataset_splits(
        dataset_name,
        data_dir=data_dir,
        seed=seed,
        test_limit=test_limit,
        use_fake_data=use_fake_data,
        download=download,
    )
    clean_examples = _build_example_payload(
        indices=clean_correct,
        labels=best_result["clean"]["labels"],
        predictions=best_result["clean"]["predictions"],
        confidences=best_result["clean"]["confidences"],
        class_names=class_names,
        image_lookup=lambda index: _raw_image_from_sample(raw_splits.test[index][0]),
    )
    clean_errors = _build_example_payload(
        indices=clean_incorrect,
        labels=best_result["clean"]["labels"],
        predictions=best_result["clean"]["predictions"],
        confidences=best_result["clean"]["confidences"],
        class_names=class_names,
        image_lookup=lambda index: _raw_image_from_sample(raw_splits.test[index][0]),
    )

    benchmark_path = ensure_corruption_benchmark(
        dataset_name=dataset_name,
        data_dir=data_dir,
        severity=severity,
        seed=seed,
        use_fake_data=use_fake_data,
        download=download,
        test_limit=test_limit,
    )
    _, raw_images, raw_labels = build_corruption_loader(
        benchmark_path=benchmark_path,
        input_size=int(DATASET_SPECS[dataset_name].input_size),
        batch_size=batch_size,
        num_workers=num_workers,
    )
    corruption_result = best_result["corruptions"][severity_key]
    corruption_correct, corruption_incorrect = _select_example_indices(
        labels=corruption_result["labels"],
        predictions=corruption_result["predictions"],
        confidences=corruption_result["confidences"],
        num_examples=num_examples_per_group,
    )
    corruption_examples = _build_example_payload(
        indices=corruption_correct,
        labels=raw_labels,
        predictions=corruption_result["predictions"],
        confidences=corruption_result["confidences"],
        class_names=class_names,
        image_lookup=lambda index: raw_images[index].cpu().numpy(),
    )
    corruption_errors = _build_example_payload(
        indices=corruption_incorrect,
        labels=raw_labels,
        predictions=corruption_result["predictions"],
        confidences=corruption_result["confidences"],
        class_names=class_names,
        image_lookup=lambda index: raw_images[index].cpu().numpy(),
    )

    clean_path = output_dir / "qualitative_clean_examples.png"
    corruption_path = output_dir / f"qualitative_severity_{severity_key}_examples.png"
    display_name = f"{humanize_model_name(str(best_result['model_name']))} ({best_result['regime']}, seed {best_result['seed']})"
    _render_qualitative_grid(
        title=f"{DATASET_SPECS[dataset_name].display_name} qualitative examples: clean, {display_name}",
        correct_examples=clean_examples,
        incorrect_examples=clean_errors,
        path=clean_path,
        num_examples_per_group=num_examples_per_group,
    )
    _render_qualitative_grid(
        title=f"{DATASET_SPECS[dataset_name].display_name} qualitative examples: severity {severity_key}, {display_name}",
        correct_examples=corruption_examples,
        incorrect_examples=corruption_errors,
        path=corruption_path,
        num_examples_per_group=num_examples_per_group,
    )
    return {
        "checkpoint_path": str(best_result["checkpoint_path"]),
        "run_name": str(best_result["run_name"]),
        "model_name": str(best_result["model_name"]),
        "regime": str(best_result["regime"]),
        "seed": int(best_result["seed"]),
        "clean_examples_path": str(clean_path),
        "corruption_examples_path": str(corruption_path),
        "severity": float(severity),
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(pstdev(values))


def aggregate_evaluations(results: list[dict[str, object]], *, severities: tuple[float, ...]) -> dict[str, dict[str, object]]:
    grouped_runs: dict[str, list[dict[str, object]]] = defaultdict(list)
    for result in results:
        key = f"{result['model_name']}::{result['regime']}"
        grouped_runs[key].append(result)

    aggregated: dict[str, dict[str, object]] = {}
    for key, runs in grouped_runs.items():
        model_name = str(runs[0]["model_name"])
        regime = str(runs[0]["regime"])
        display_name = f"{humanize_model_name(model_name)} ({regime})"
        clean_scores = [float(run["clean"]["accuracy"]) for run in runs]
        corruption_scores = [float(run["mean_corruption_accuracy"]) for run in runs]
        robustness_drops = [float(run["robustness_drop"]) for run in runs]
        clean_macro_f1 = [float(run["clean"]["macro_f1"]) for run in runs]
        per_severity: dict[str, dict[str, float]] = {}
        clean_confusion = sum((run["clean"]["confusion_matrix"] for run in runs), torch.zeros_like(runs[0]["clean"]["confusion_matrix"]))

        for severity in severities:
            severity_key = f"{severity:.1f}"
            values = [float(run["corruptions"][severity_key]["accuracy"]) for run in runs]
            macro_f1_values = [float(run["corruptions"][severity_key]["macro_f1"]) for run in runs]
            confusion = sum(
                (run["corruptions"][severity_key]["confusion_matrix"] for run in runs),
                torch.zeros_like(runs[0]["corruptions"][severity_key]["confusion_matrix"]),
            )
            per_severity[severity_key] = {
                "accuracy_mean": _mean_std(values)[0],
                "accuracy_std": _mean_std(values)[1],
                "macro_f1_mean": _mean_std(macro_f1_values)[0],
                "macro_f1_std": _mean_std(macro_f1_values)[1],
                "confusion_matrix": confusion,
            }

        aggregated[key] = {
            "model_name": model_name,
            "regime": regime,
            "display_name": display_name,
            "seeds": [int(run["seed"]) for run in runs],
            "clean_accuracy_mean": _mean_std(clean_scores)[0],
            "clean_accuracy_std": _mean_std(clean_scores)[1],
            "clean_macro_f1_mean": _mean_std(clean_macro_f1)[0],
            "clean_macro_f1_std": _mean_std(clean_macro_f1)[1],
            "mean_corruption_accuracy_mean": _mean_std(corruption_scores)[0],
            "mean_corruption_accuracy_std": _mean_std(corruption_scores)[1],
            "robustness_drop_mean": _mean_std(robustness_drops)[0],
            "robustness_drop_std": _mean_std(robustness_drops)[1],
            "clean_confusion_matrix": clean_confusion,
            "per_severity": per_severity,
            "runs": runs,
        }
    return aggregated


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict[str, object]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_detailed_rows(results: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        rows.append(
            {
                "run_name": result["run_name"],
                "dataset": result["dataset_name"],
                "model": result["model_name"],
                "regime": result["regime"],
                "seed": result["seed"],
                "split": "clean",
                "severity": 0.0,
                "loss": result["clean"]["loss"],
                "accuracy": result["clean"]["accuracy"],
                "macro_f1": result["clean"]["macro_f1"],
            }
        )
        for severity, corruption in result["corruptions"].items():
            rows.append(
                {
                    "run_name": result["run_name"],
                    "dataset": result["dataset_name"],
                    "model": result["model_name"],
                    "regime": result["regime"],
                    "seed": result["seed"],
                    "split": "corruption",
                    "severity": float(severity),
                    "loss": corruption["loss"],
                    "accuracy": corruption["accuracy"],
                    "macro_f1": corruption["macro_f1"],
                }
            )
    return rows


def build_group_summary_rows(aggregated: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for key in sorted(aggregated.keys()):
        group = aggregated[key]
        rows.append(
            {
                "model": group["model_name"],
                "regime": group["regime"],
                "clean_accuracy_mean": group["clean_accuracy_mean"],
                "clean_accuracy_std": group["clean_accuracy_std"],
                "mean_corruption_accuracy_mean": group["mean_corruption_accuracy_mean"],
                "mean_corruption_accuracy_std": group["mean_corruption_accuracy_std"],
                "robustness_drop_mean": group["robustness_drop_mean"],
                "robustness_drop_std": group["robustness_drop_std"],
                "clean_macro_f1_mean": group["clean_macro_f1_mean"],
                "clean_macro_f1_std": group["clean_macro_f1_std"],
            }
        )
    return rows


def build_ranking_rows(aggregated: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    ordered = sorted(
        aggregated.values(),
        key=lambda group: group["mean_corruption_accuracy_mean"],
        reverse=True,
    )
    rows = []
    for rank, group in enumerate(ordered, start=1):
        rows.append(
            {
                "rank": rank,
                "model": group["model_name"],
                "regime": group["regime"],
                "mean_corruption_accuracy_mean": group["mean_corruption_accuracy_mean"],
                "clean_accuracy_mean": group["clean_accuracy_mean"],
                "robustness_drop_mean": group["robustness_drop_mean"],
            }
        )
    return rows


def plot_accuracy_curve(
    aggregated: dict[str, dict[str, object]],
    *,
    severities: tuple[float, ...],
    path: Path,
) -> None:
    ensure_dir(path.parent)
    plt.figure(figsize=(8, 4.8))
    for key in sorted(aggregated.keys()):
        group = aggregated[key]
        severity_points = [0.0, *severities]
        accuracy_points = [group["clean_accuracy_mean"]]
        accuracy_points.extend(group["per_severity"][f"{severity:.1f}"]["accuracy_mean"] for severity in severities)
        plt.plot(severity_points, accuracy_points, marker="o", label=group["display_name"])
    plt.xlabel("Corruption Severity")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Severity")
    plt.xticks(severity_points)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _format_confusion_axis(axis, matrix: torch.Tensor, title: str) -> None:
    axis.imshow(matrix, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    if matrix.shape[0] <= 15:
        axis.set_xticks(range(matrix.shape[0]))
        axis.set_yticks(range(matrix.shape[0]))
    else:
        axis.set_xticks([])
        axis.set_yticks([])


def plot_confusion_matrices(
    aggregated: dict[str, dict[str, object]],
    *,
    highest_severity: str,
    path: Path,
) -> None:
    ensure_dir(path.parent)
    if not aggregated:
        return
    ordered = sorted(
        aggregated.values(),
        key=lambda group: group["mean_corruption_accuracy_mean"],
        reverse=True,
    )
    selected = [ordered[0]]
    if len(ordered) > 1:
        selected.append(ordered[-1])

    figure, axes = plt.subplots(len(selected), 2, figsize=(10, 4 * len(selected)))
    if len(selected) == 1:
        axes = np.array([axes])

    for row_index, group in enumerate(selected):
        _format_confusion_axis(axes[row_index][0], group["clean_confusion_matrix"], f"{group['display_name']} Clean")
        _format_confusion_axis(
            axes[row_index][1],
            group["per_severity"][highest_severity]["confusion_matrix"],
            f"{group['display_name']} Severity {highest_severity}",
        )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def build_summary_payload(
    *,
    dataset_name: str,
    detailed_results: list[dict[str, object]],
    aggregated: dict[str, dict[str, object]],
    severities: tuple[float, ...],
    qualitative_artifacts: dict[str, object] | None = None,
) -> dict[str, object]:
    payload = {
        "dataset": dataset_name,
        "severities": list(severities),
        "runs": [
            {
                "run_name": result["run_name"],
                "checkpoint_path": result["checkpoint_path"],
                "model": result["model_name"],
                "regime": result["regime"],
                "seed": result["seed"],
                "clean_accuracy": result["clean"]["accuracy"],
                "mean_corruption_accuracy": result["mean_corruption_accuracy"],
                "robustness_drop": result["robustness_drop"],
            }
            for result in detailed_results
        ],
        "aggregated": {
            key: {
                "display_name": value["display_name"],
                "seeds": value["seeds"],
                "clean_accuracy_mean": value["clean_accuracy_mean"],
                "clean_accuracy_std": value["clean_accuracy_std"],
                "mean_corruption_accuracy_mean": value["mean_corruption_accuracy_mean"],
                "mean_corruption_accuracy_std": value["mean_corruption_accuracy_std"],
                "robustness_drop_mean": value["robustness_drop_mean"],
                "robustness_drop_std": value["robustness_drop_std"],
            }
            for key, value in aggregated.items()
        },
    }
    if qualitative_artifacts is not None:
        payload["qualitative_artifacts"] = qualitative_artifacts
    return payload
