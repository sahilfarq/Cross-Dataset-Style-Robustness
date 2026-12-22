from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "results" / "generated"
REPORT_GENERATED_DIR = PROJECT_ROOT / "report" / "generated"
RESULTS_SUMMARY_PATH = PROJECT_ROOT / "results" / "final_results_template.md"
DATASETS = ("gtsrb", "eurosat")
SEVERITIES = ("0.2", "0.4", "0.6", "0.8")
MAIN_ORDER = [
    ("small_cnn", "clean"),
    ("small_cnn", "randomized"),
    ("deep_cnn", "clean"),
    ("deep_cnn", "randomized"),
    ("resnet18", "clean"),
    ("resnet18", "randomized"),
]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def ensure_complete_outputs() -> None:
    required = []
    for dataset in DATASETS:
        dataset_dir = RESULTS_ROOT / dataset
        required.extend(
            [
                dataset_dir / "dataset_model_summary.csv",
                dataset_dir / "ranking_table.csv",
                dataset_dir / "evaluation_detailed.csv",
                dataset_dir / "evaluation_summary.json",
                dataset_dir / "accuracy_vs_severity.png",
                dataset_dir / "best_vs_worst_confusions.png",
            ]
        )
    for dataset in DATASETS:
        required.extend(
            [
                RESULTS_ROOT / "ablation" / dataset / "ablation_metrics.csv",
                RESULTS_ROOT / "ablation" / dataset / "ablation_summary.json",
            ]
        )
    missing = [path for path in required if not path.exists()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Submission artifacts are incomplete. Missing:\n{joined}")


def humanize_model(model_name: str) -> str:
    return {
        "small_cnn": "Small CNN",
        "deep_cnn": "Deep CNN",
        "resnet18": "ResNet-18",
    }[model_name]


def humanize_regime(regime: str) -> str:
    return "Clean" if regime == "clean" else "Randomized"


def pct_tex(value: float) -> str:
    return f"{value * 100:.2f}\\%"


def pct_tex_pm(mean_value: float, std_value: float) -> str:
    return f"{mean_value * 100:.2f}\\% $\\pm$ {std_value * 100:.2f}\\%"


def pct_md(value: float) -> str:
    return f"{value * 100:.2f}%"


def pct_md_pm(mean_value: float, std_value: float) -> str:
    return f"{mean_value * 100:.2f}% ± {std_value * 100:.2f}%"


def dataset_rows(dataset: str) -> list[dict[str, str]]:
    rows = load_csv(RESULTS_ROOT / dataset / "dataset_model_summary.csv")
    if len(rows) != 6:
        raise ValueError(f"Expected 6 grouped rows for {dataset}, found {len(rows)}.")
    return rows


def detailed_rows(dataset: str) -> list[dict[str, str]]:
    return load_csv(RESULTS_ROOT / dataset / "evaluation_detailed.csv")


def ranking_rows(dataset: str) -> list[dict[str, str]]:
    rows = load_csv(RESULTS_ROOT / dataset / "ranking_table.csv")
    if len(rows) != 6:
        raise ValueError(f"Expected 6 ranking rows for {dataset}, found {len(rows)}.")
    return rows


def main_table_lookup(dataset: str) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["model"], row["regime"]): row for row in dataset_rows(dataset)}


def best_clean_row(dataset: str) -> dict[str, str]:
    return max(dataset_rows(dataset), key=lambda row: float(row["clean_accuracy_mean"]))


def best_robust_row(dataset: str) -> dict[str, str]:
    return max(dataset_rows(dataset), key=lambda row: float(row["mean_corruption_accuracy_mean"]))


def best_config_label(row: dict[str, str]) -> str:
    return f"{humanize_model(row['model'])} ({humanize_regime(row['regime'])})"


def cross_dataset_observation(dataset: str) -> str:
    clean_row = best_clean_row(dataset)
    robust_row = best_robust_row(dataset)
    if clean_row["model"] == robust_row["model"] and clean_row["regime"] == robust_row["regime"]:
        return "Same configuration leads both clean and robust metrics."
    if robust_row["regime"] == "randomized":
        return "Randomized training leads robustness while clean leader differs."
    return "Clean and robust leaders differ across objectives."


def ablation_takeaway(rows: list[dict[str, str]], row: dict[str, str]) -> str:
    full_row = next(candidate for candidate in rows if candidate["mode"] == "full")
    best_row = max(rows, key=lambda candidate: float(candidate["mean_corruption_accuracy"]))
    value = float(row["mean_corruption_accuracy"])
    full_value = float(full_row["mean_corruption_accuracy"])
    if row["mode"] == best_row["mode"]:
        return "Best corruption robustness on this dataset."
    if abs(value - full_value) <= 0.005:
        return "Close to full augmentation."
    if value < full_value:
        return "Lower robustness than full augmentation."
    return "Outperforms full augmentation."


def aggregate_per_severity(dataset: str, model: str, regime: str) -> dict[str, float]:
    rows = [
        row
        for row in detailed_rows(dataset)
        if row["model"] == model and row["regime"] == regime and row["split"] == "corruption"
    ]
    if not rows:
        raise ValueError(f"No per-severity rows found for {dataset} {model} {regime}.")
    values: dict[str, list[float]] = {severity: [] for severity in SEVERITIES}
    for row in rows:
        severity = f"{float(row['severity']):.1f}"
        if severity in values:
            values[severity].append(float(row["accuracy"]))
    return {severity: mean(entries) for severity, entries in values.items()}


def figure_block() -> str:
    gtsrb_dir = RESULTS_ROOT / "gtsrb"
    eurosat_dir = RESULTS_ROOT / "eurosat"
    blocks: list[str] = []

    if (gtsrb_dir / "accuracy_vs_severity.png").exists() and (eurosat_dir / "accuracy_vs_severity.png").exists():
        blocks.append(
            r"""
\subsection{Accuracy Curves}

\begin{figure}[t]
\centering
\includegraphics[width=0.48\textwidth]{results/generated/gtsrb/accuracy_vs_severity.png}
\includegraphics[width=0.48\textwidth]{results/generated/eurosat/accuracy_vs_severity.png}
\caption{Accuracy versus corruption severity for GTSRB (left) and EuroSAT (right).}
\end{figure}
""".strip()
        )

    if (gtsrb_dir / "best_vs_worst_confusions.png").exists() and (eurosat_dir / "best_vs_worst_confusions.png").exists():
        blocks.append(
            r"""
\subsection{Confusion Matrices}

\begin{figure}[t]
\centering
\includegraphics[width=0.48\textwidth]{results/generated/gtsrb/best_vs_worst_confusions.png}
\includegraphics[width=0.48\textwidth]{results/generated/eurosat/best_vs_worst_confusions.png}
\caption{Best-versus-worst grouped confusion matrices for GTSRB (left) and EuroSAT (right).}
\end{figure}
""".strip()
        )

    if (gtsrb_dir / "qualitative_severity_0.8_examples.png").exists() and (eurosat_dir / "qualitative_severity_0.8_examples.png").exists():
        blocks.append(
            r"""
\subsection{Qualitative Results}

\begin{figure}[t]
\centering
\includegraphics[width=0.48\textwidth]{results/generated/gtsrb/qualitative_severity_0.8_examples.png}
\includegraphics[width=0.48\textwidth]{results/generated/eurosat/qualitative_severity_0.8_examples.png}
\caption{Representative correct and incorrect predictions at severity 0.8 for the best robustness run on each dataset.}
\end{figure}
""".strip()
        )
    return "\n\n".join(blocks)


def build_results_section_tex() -> str:
    lines: list[str] = []
    lines.append(
        "The final results are generated from the completed 36-run main grid and 8 ablation runs. "
        "Tables report mean and population standard deviation across three seeds for the main configurations."
    )

    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        lookup = main_table_lookup(dataset)
        lines.append(f"\\subsection{{{display_name} Main Results}}")
        lines.append("\\small")
        lines.append(r"\begin{tabularx}{\textwidth}{@{}l l Y Y Y Y@{}}")
        lines.append(r"\toprule")
        lines.append(r"Model & Regime & Clean Accuracy (mean +/- std) & Mean Corruption Accuracy (mean +/- std) & Macro F1 (mean +/- std) & Robustness Drop (mean +/- std) \\")
        lines.append(r"\midrule")
        for model_name, regime in MAIN_ORDER:
            row = lookup[(model_name, regime)]
            lines.append(
                " & ".join(
                    [
                        humanize_model(model_name),
                        humanize_regime(regime),
                        pct_tex_pm(float(row["clean_accuracy_mean"]), float(row["clean_accuracy_std"])),
                        pct_tex_pm(float(row["mean_corruption_accuracy_mean"]), float(row["mean_corruption_accuracy_std"])),
                        pct_tex_pm(float(row["clean_macro_f1_mean"]), float(row["clean_macro_f1_std"])),
                        pct_tex_pm(float(row["robustness_drop_mean"]), float(row["robustness_drop_std"])),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabularx}")
        lines.append(r"\normalsize")

    lines.append(r"\subsection{Cross-Dataset Ranking}")
    lines.append(r"\begin{tabularx}{\textwidth}{@{}l Y Y Y@{}}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & Best Clean Configuration & Best Robust Configuration & Main Observation \\")
    lines.append(r"\midrule")
    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        lines.append(
            " & ".join(
                [
                    display_name,
                    best_config_label(best_clean_row(dataset)),
                    best_config_label(best_robust_row(dataset)),
                    cross_dataset_observation(dataset),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")

    lines.append(r"\subsection{Ablation Summary}")
    lines.append(r"\small")
    lines.append(r"\begin{tabularx}{\textwidth}{@{}l l c c c Y@{}}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & Mode & Clean Accuracy & Mean Corruption Accuracy & Robustness Drop & Takeaway \\")
    lines.append(r"\midrule")
    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        rows = load_csv(RESULTS_ROOT / "ablation" / dataset / "ablation_metrics.csv")
        order = ["geometric", "photometric", "sensor", "full"]
        row_lookup = {row["mode"]: row for row in rows}
        for mode in order:
            row = row_lookup[mode]
            lines.append(
                " & ".join(
                    [
                        display_name,
                        mode.capitalize(),
                        pct_tex(float(row["clean_accuracy"])),
                        pct_tex(float(row["mean_corruption_accuracy"])),
                        pct_tex(float(row["robustness_drop"])),
                        ablation_takeaway(rows, row),
                    ]
                )
                + r" \\"
            )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")
    lines.append(r"\normalsize")

    figures = figure_block()
    if figures:
        lines.append(figures)

    return "\n".join(lines) + "\n"


def build_abstract_addendum() -> str:
    gtsrb_best = best_robust_row("gtsrb")
    eurosat_best = best_robust_row("eurosat")
    randomized_wins = sum(1 for dataset in DATASETS if best_robust_row(dataset)["regime"] == "randomized")
    return (
        " In the completed main grid, the best robustness result on GTSRB came from "
        f"{best_config_label(gtsrb_best)} with {pct_tex(float(gtsrb_best['mean_corruption_accuracy_mean']))} mean corruption accuracy, "
        "while the best robustness result on EuroSAT came from "
        f"{best_config_label(eurosat_best)} with {pct_tex(float(eurosat_best['mean_corruption_accuracy_mean']))}. "
        f"Randomized training was part of the strongest robust configuration on {randomized_wins} of the 2 datasets.\n"
    )


def build_conclusion_addendum() -> str:
    wins = {
        dataset: best_robust_row(dataset)["regime"] == "randomized"
        for dataset in DATASETS
    }
    if all(wins.values()):
        sentence = " In the final results, randomized training improved the best robustness outcome on both datasets."
    elif any(wins.values()):
        winning_datasets = ", ".join(dataset.upper() for dataset, flag in wins.items() if flag)
        sentence = f" In the final results, randomized training improved the best robustness outcome on {winning_datasets} but not on both datasets."
    else:
        sentence = " In the final results, the strongest robustness configurations did not come from randomized training."
    return sentence + "\n"


def build_results_markdown() -> str:
    lines = ["# Final Results Summary", "", "Generated from the completed main grid, evaluation outputs, and ablation runs.", ""]

    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        lookup = main_table_lookup(dataset)
        lines.extend([f"## {display_name}", "", "| Model | Regime | Clean Accuracy (mean +/- std) | Mean Corruption Accuracy (mean +/- std) | Macro F1 (mean +/- std) | Robustness Drop (mean +/- std) |", "| --- | --- | --- | --- | --- | --- |"])
        for model_name, regime in MAIN_ORDER:
            row = lookup[(model_name, regime)]
            lines.append(
                "| "
                + " | ".join(
                    [
                        humanize_model(model_name),
                        humanize_regime(regime),
                        pct_md_pm(float(row["clean_accuracy_mean"]), float(row["clean_accuracy_std"])),
                        pct_md_pm(float(row["mean_corruption_accuracy_mean"]), float(row["mean_corruption_accuracy_std"])),
                        pct_md_pm(float(row["clean_macro_f1_mean"]), float(row["clean_macro_f1_std"])),
                        pct_md_pm(float(row["robustness_drop_mean"]), float(row["robustness_drop_std"])),
                    ]
                )
                + " |"
            )
        lines.append("")

    lines.extend(["## Per-Severity Summary", "", "| Dataset | Model | Regime | Severity 0.2 | Severity 0.4 | Severity 0.6 | Severity 0.8 |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        best_row = best_robust_row(dataset)
        per_severity = aggregate_per_severity(dataset, best_row["model"], best_row["regime"])
        lines.append(
            "| "
            + " | ".join(
                [
                    display_name,
                    humanize_model(best_row["model"]),
                    humanize_regime(best_row["regime"]),
                    pct_md(per_severity["0.2"]),
                    pct_md(per_severity["0.4"]),
                    pct_md(per_severity["0.6"]),
                    pct_md(per_severity["0.8"]),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.extend(["## Cross-Dataset Ranking", "", "| Dataset | Best Clean Configuration | Best Robust Configuration | Main Observation |", "| --- | --- | --- | --- |"])
    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        lines.append(
            "| "
            + " | ".join(
                [
                    display_name,
                    best_config_label(best_clean_row(dataset)),
                    best_config_label(best_robust_row(dataset)),
                    cross_dataset_observation(dataset),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.extend(["## Ablations", "", "| Dataset | Mode | Clean Accuracy | Mean Corruption Accuracy | Robustness Drop | Takeaway |", "| --- | --- | --- | --- | --- | --- |"])
    for dataset, display_name in (("gtsrb", "GTSRB"), ("eurosat", "EuroSAT")):
        rows = load_csv(RESULTS_ROOT / "ablation" / dataset / "ablation_metrics.csv")
        row_lookup = {row["mode"]: row for row in rows}
        for mode in ["geometric", "photometric", "sensor", "full"]:
            row = row_lookup[mode]
            lines.append(
                "| "
                + " | ".join(
                    [
                        display_name,
                        mode.capitalize(),
                        pct_md(float(row["clean_accuracy"])),
                        pct_md(float(row["mean_corruption_accuracy"])),
                        pct_md(float(row["robustness_drop"])),
                        ablation_takeaway(rows, row),
                    ]
                )
                + " |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_complete_outputs()
    REPORT_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_GENERATED_DIR / "results_section.tex").write_text(build_results_section_tex())
    (REPORT_GENERATED_DIR / "abstract_addendum.tex").write_text(build_abstract_addendum())
    (REPORT_GENERATED_DIR / "conclusion_addendum.tex").write_text(build_conclusion_addendum())
    RESULTS_SUMMARY_PATH.write_text(build_results_markdown())
    print("Populated report/generated artifacts and results/final_results_template.md")


if __name__ == "__main__":
    main()
