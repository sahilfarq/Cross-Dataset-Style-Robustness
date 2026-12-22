from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import TrainingConfig
from src.utils import ensure_dir, save_history_csv, save_json


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float


@dataclass
class TrainingArtifacts:
    history: list[dict[str, float]]
    summary: dict[str, object]
    checkpoint_path: Path
    history_path: Path
    summary_path: Path


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> EvaluationResult:
    is_training = optimizer is not None
    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(inputs)
            loss = criterion(logits, targets)
            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()

    return EvaluationResult(
        loss=total_loss / max(total_samples, 1),
        accuracy=total_correct / max(total_samples, 1),
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EvaluationResult:
    return _run_epoch(model, loader, criterion=criterion, device=device, optimizer=None)


def train_model(
    *,
    model: nn.Module,
    config: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> TrainingArtifacts:
    ensure_dir(config.checkpoint_dir)
    ensure_dir(config.output_dir)

    checkpoint_path = config.checkpoint_dir / config.checkpoint_name
    history_path = config.output_dir / f"{config.run_name}_history.csv"
    summary_path = config.output_dir / f"{config.run_name}_summary.json"

    best_val_accuracy = -1.0
    completed_epochs = 0
    early_stopped = False
    stale_epochs = 0
    history: list[dict[str, float]] = []

    model.to(device)
    started = perf_counter()

    for epoch in range(1, config.epochs + 1):
        train_result = _run_epoch(model, train_loader, criterion, device=device, optimizer=optimizer)
        val_result = evaluate_model(model, val_loader, criterion, device=device)
        completed_epochs = epoch
        row = {
            "epoch": float(epoch),
            "train_loss": train_result.loss,
            "train_accuracy": train_result.accuracy,
            "val_loss": val_result.loss,
            "val_accuracy": val_result.accuracy,
        }
        history.append(row)

        improved = val_result.accuracy > best_val_accuracy + 1e-8
        if val_result.accuracy >= best_val_accuracy:
            best_val_accuracy = val_result.accuracy
            torch.save(
                {
                    "dataset_name": config.dataset_name,
                    "model_name": config.model_name,
                    "regime": config.regime,
                    "state_dict": model.state_dict(),
                    "config": config.to_dict(),
                    "epoch": epoch,
                    "best_val_accuracy": best_val_accuracy,
                },
                checkpoint_path,
            )
        if improved:
            stale_epochs = 0
        elif (
            config.early_stopping_patience is not None
            and epoch >= config.min_epochs
            and config.early_stopping_patience >= 0
        ):
            stale_epochs += 1
            if stale_epochs >= config.early_stopping_patience:
                early_stopped = True
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_result = evaluate_model(model, test_loader, criterion, device=device)
    duration_seconds = perf_counter() - started

    summary = {
        "run_name": config.run_name,
        "dataset_name": config.dataset_name,
        "model_name": config.model_name,
        "regime": config.regime,
        "seed": config.seed,
        "device": str(device),
        "epochs": config.epochs,
        "epochs_completed": completed_epochs,
        "early_stopped": early_stopped,
        "best_val_accuracy": best_val_accuracy,
        "test_loss": test_result.loss,
        "test_accuracy": test_result.accuracy,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "duration_seconds": duration_seconds,
        "config": config.to_dict(),
    }
    save_history_csv(history_path, history)
    save_json(summary_path, summary)
    return TrainingArtifacts(
        history=history,
        summary=summary,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        summary_path=summary_path,
    )
