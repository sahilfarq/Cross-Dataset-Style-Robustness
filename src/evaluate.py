from __future__ import annotations

import argparse
from pathlib import Path

from src.config import CORRUPTION_SEVERITIES, DATASET_SPECS, DATA_DIR, RESULTS_DIR
from src.evaluation_utils import (
    aggregate_evaluations,
    build_detailed_rows,
    build_group_summary_rows,
    build_ranking_rows,
    build_summary_payload,
    evaluate_checkpoint,
    plot_accuracy_curve,
    plot_confusion_matrices,
    save_qualitative_examples_for_best_run,
    save_csv,
    save_json,
)
from src.utils import ensure_dir, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one dataset across multiple checkpoints.")
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS.keys()), required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=4107)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--use-fake-data", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument(
        "--severity-values",
        type=float,
        nargs="*",
        default=list(CORRUPTION_SEVERITIES),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    severities = tuple(float(value) for value in args.severity_values)
    dataset_output_dir = Path(args.output_dir) / args.dataset
    ensure_dir(dataset_output_dir)

    detailed_results = [
        evaluate_checkpoint(
            Path(checkpoint),
            dataset_name=args.dataset,
            data_dir=Path(args.data_dir),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            severities=severities,
            use_fake_data=args.use_fake_data,
            download=not args.skip_download,
            test_limit=args.test_limit,
        )
        for checkpoint in args.checkpoints
    ]
    aggregated = aggregate_evaluations(detailed_results, severities=severities)
    highest_severity = f"{max(severities):.1f}"
    qualitative_artifacts = save_qualitative_examples_for_best_run(
        detailed_results=detailed_results,
        dataset_name=args.dataset,
        data_dir=Path(args.data_dir),
        output_dir=dataset_output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        severity=max(severities),
        use_fake_data=args.use_fake_data,
        download=not args.skip_download,
        test_limit=args.test_limit,
    )

    save_csv(dataset_output_dir / "evaluation_detailed.csv", build_detailed_rows(detailed_results))
    save_csv(dataset_output_dir / "dataset_model_summary.csv", build_group_summary_rows(aggregated))
    save_csv(dataset_output_dir / "ranking_table.csv", build_ranking_rows(aggregated))
    save_json(
        dataset_output_dir / "evaluation_summary.json",
        build_summary_payload(
            dataset_name=args.dataset,
            detailed_results=detailed_results,
            aggregated=aggregated,
            severities=severities,
            qualitative_artifacts=qualitative_artifacts,
        ),
    )
    plot_accuracy_curve(aggregated, severities=severities, path=dataset_output_dir / "accuracy_vs_severity.png")
    plot_confusion_matrices(
        aggregated,
        highest_severity=highest_severity,
        path=dataset_output_dir / "best_vs_worst_confusions.png",
    )

    print(f"Saved evaluation outputs to {dataset_output_dir}")


if __name__ == "__main__":
    main()
