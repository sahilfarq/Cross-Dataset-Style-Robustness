from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from src.config import CHECKPOINT_DIR, CORRUPTION_SEVERITIES, DATASET_SPECS, DATA_DIR, RESULTS_DIR, build_training_config
from src.dataset import create_dataloaders
from src.evaluation_utils import evaluate_checkpoint, save_csv, save_json
from src.models import create_model
from src.pipelines import build_eval_pipeline, build_train_pipeline
from src.training import train_model
from src.utils import ensure_dir, resolve_device, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run augmentation-group ablations for Deep CNN.")
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS.keys()), required=True)
    parser.add_argument("--model", choices=("deep_cnn",), default="deep_cnn")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("geometric", "photometric", "sensor", "full"),
        default=["geometric", "photometric", "sensor", "full"],
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=4107)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR / "ablation"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--severity-min", type=float, default=0.0)
    parser.add_argument("--severity-max", type=float, default=0.8)
    parser.add_argument("--use-fake-data", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir) / args.dataset
    checkpoint_dir = Path(args.checkpoint_dir)
    ensure_dir(output_dir)
    ensure_dir(checkpoint_dir)

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {"dataset": args.dataset, "modes": {}}

    for mode in args.modes:
        seed_everything(args.seed)
        mode_output_dir = output_dir / mode
        ensure_dir(mode_output_dir)
        config = build_training_config(
            args.dataset,
            args.model,
            "randomized",
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=args.device,
            data_dir=Path(args.data_dir),
            checkpoint_dir=checkpoint_dir,
            output_dir=mode_output_dir,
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
            augmentation_mode=mode,
            run_tag="ablation",
        )
        dataloaders = create_dataloaders(
            config.dataset_name,
            data_dir=config.data_dir,
            batch_size=config.batch_size,
            seed=config.seed,
            train_transform=build_train_pipeline(
                input_size=config.input_size,
                regime=config.regime,
                seed=config.seed,
                augmentation_mode=config.augmentation_mode,
                severity_min=config.severity_min,
                severity_max=config.severity_max,
            ),
            eval_transform=build_eval_pipeline(input_size=config.input_size),
            num_workers=config.num_workers,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            test_limit=config.test_limit,
            use_fake_data=config.use_fake_data,
            download=config.download,
        )
        model = create_model(config.model_name, num_classes=config.num_classes, pretrained=config.pretrained)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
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
        evaluation = evaluate_checkpoint(
            artifacts.checkpoint_path,
            dataset_name=args.dataset,
            data_dir=config.data_dir,
            device=device,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            seed=config.seed,
            severities=CORRUPTION_SEVERITIES,
            use_fake_data=config.use_fake_data,
            download=config.download,
            test_limit=config.test_limit,
        )
        summary["modes"][mode] = {
            "run_name": config.run_name,
            "checkpoint_path": str(artifacts.checkpoint_path),
            "best_val_accuracy": artifacts.summary["best_val_accuracy"],
            "clean_accuracy": evaluation["clean"]["accuracy"],
            "mean_corruption_accuracy": evaluation["mean_corruption_accuracy"],
            "robustness_drop": evaluation["robustness_drop"],
        }
        rows.append(
            {
                "dataset": args.dataset,
                "mode": mode,
                "run_name": config.run_name,
                "best_val_accuracy": artifacts.summary["best_val_accuracy"],
                "clean_accuracy": evaluation["clean"]["accuracy"],
                "mean_corruption_accuracy": evaluation["mean_corruption_accuracy"],
                "robustness_drop": evaluation["robustness_drop"],
            }
        )

    save_csv(output_dir / "ablation_metrics.csv", rows)
    save_json(output_dir / "ablation_summary.json", summary)
    print(f"Saved ablation outputs to {output_dir}")


if __name__ == "__main__":
    main()
