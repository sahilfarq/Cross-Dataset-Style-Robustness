from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from src.config import CHECKPOINT_DIR, DATA_DIR, DATASET_SPECS, RESULTS_DIR, build_training_config
from src.dataset import create_dataloaders
from src.models import create_model
from src.pipelines import build_eval_pipeline, build_train_pipeline
from src.training import train_model
from src.utils import resolve_device, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a style-robust image classifier.")
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS.keys()), required=True)
    parser.add_argument("--model", choices=("small_cnn", "deep_cnn", "resnet18"), required=True)
    parser.add_argument("--regime", choices=("clean", "randomized"), required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=4107)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--severity-min", type=float, default=0.0)
    parser.add_argument("--severity-max", type=float, default=0.8)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--augmentation-mode",
        choices=("clean", "geometric", "photometric", "sensor", "full"),
        default="clean",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--use-fake-data", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = build_training_config(
        args.dataset,
        args.model,
        args.regime,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        pretrained=False if args.no_pretrained else None,
        seed=args.seed,
        device=args.device,
        data_dir=Path(args.data_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        output_dir=Path(args.output_dir),
        num_workers=args.num_workers,
        early_stopping_patience=args.early_stopping_patience,
        min_epochs=args.min_epochs,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
        use_fake_data=args.use_fake_data,
        download=not args.skip_download,
        severity_min=args.severity_min,
        severity_max=args.severity_max,
        augmentation_mode=args.augmentation_mode,
        run_tag=args.run_tag,
    )

    seed_everything(config.seed)
    device = resolve_device(config.device)
    train_transform = build_train_pipeline(
        input_size=config.input_size,
        regime=config.regime,
        seed=config.seed,
        augmentation_mode=config.augmentation_mode,
        severity_min=config.severity_min,
        severity_max=config.severity_max,
    )
    eval_transform = build_eval_pipeline(input_size=config.input_size)
    dataloaders = create_dataloaders(
        config.dataset_name,
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        seed=config.seed,
        train_transform=train_transform,
        eval_transform=eval_transform,
        num_workers=config.num_workers,
        train_limit=config.train_limit,
        val_limit=config.val_limit,
        test_limit=config.test_limit,
        use_fake_data=config.use_fake_data,
        download=config.download,
    )
    model = create_model(
        config.model_name,
        num_classes=config.num_classes,
        pretrained=config.pretrained,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    artifacts = train_model(
        model=model,
        config=config,
        train_loader=dataloaders.train,
        val_loader=dataloaders.val,
        test_loader=dataloaders.test,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )
    print(f"Run name: {config.run_name}")
    print(f"Saved checkpoint to {artifacts.checkpoint_path}")
    print(f"Saved summary to {artifacts.summary_path}")
    print(f"Best validation accuracy: {artifacts.summary['best_val_accuracy']:.4f}")
    print(f"Test accuracy: {artifacts.summary['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
