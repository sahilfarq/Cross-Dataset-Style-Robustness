# Final Results Template

Fill these tables after the full 3-seed experiment grid completes.

## Main Tables

### GTSRB

Source:

- `results/generated/gtsrb/dataset_model_summary.csv`
- `results/generated/gtsrb/ranking_table.csv`

| Model | Regime | Clean Accuracy (mean +/- std) | Mean Corruption Accuracy (mean +/- std) | Macro F1 (mean +/- std) | Robustness Drop (mean +/- std) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Small CNN | Clean | TODO | TODO | TODO | TODO | |
| Small CNN | Randomized | TODO | TODO | TODO | TODO | |
| Deep CNN | Clean | TODO | TODO | TODO | TODO | |
| Deep CNN | Randomized | TODO | TODO | TODO | TODO | |
| ResNet-18 | Clean | TODO | TODO | TODO | TODO | |
| ResNet-18 | Randomized | TODO | TODO | TODO | TODO | |

### EuroSAT

Source:

- `results/generated/eurosat/dataset_model_summary.csv`
- `results/generated/eurosat/ranking_table.csv`

| Model | Regime | Clean Accuracy (mean +/- std) | Mean Corruption Accuracy (mean +/- std) | Macro F1 (mean +/- std) | Robustness Drop (mean +/- std) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Small CNN | Clean | TODO | TODO | TODO | TODO | |
| Small CNN | Randomized | TODO | TODO | TODO | TODO | |
| Deep CNN | Clean | TODO | TODO | TODO | TODO | |
| Deep CNN | Randomized | TODO | TODO | TODO | TODO | |
| ResNet-18 | Clean | TODO | TODO | TODO | TODO | |
| ResNet-18 | Randomized | TODO | TODO | TODO | TODO | |

## Per-Severity Summary

Copy the per-severity values you want to discuss from each dataset's `evaluation_detailed.csv`.

| Dataset | Model | Regime | Severity 0.2 | Severity 0.4 | Severity 0.6 | Severity 0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| GTSRB | TODO | TODO | TODO | TODO | TODO | TODO |
| EuroSAT | TODO | TODO | TODO | TODO | TODO | TODO |

## Cross-Dataset Ranking

| Dataset | Best Clean Configuration | Best Robust Configuration | Main Observation |
| --- | --- | --- | --- |
| GTSRB | TODO | TODO | TODO |
| EuroSAT | TODO | TODO | TODO |

## Ablations

Source:

- `results/generated/ablation/gtsrb/ablation_metrics.csv`
- `results/generated/ablation/eurosat/ablation_metrics.csv`

| Dataset | Mode | Clean Accuracy | Mean Corruption Accuracy | Robustness Drop | Takeaway |
| --- | --- | --- | --- | --- | --- |
| GTSRB | Geometric | TODO | TODO | TODO | TODO |
| GTSRB | Photometric | TODO | TODO | TODO | TODO |
| GTSRB | Sensor | TODO | TODO | TODO | TODO |
| GTSRB | Full | TODO | TODO | TODO | TODO |
| EuroSAT | Geometric | TODO | TODO | TODO | TODO |
| EuroSAT | Photometric | TODO | TODO | TODO | TODO |
| EuroSAT | Sensor | TODO | TODO | TODO | TODO |
| EuroSAT | Full | TODO | TODO | TODO | TODO |

## Figures To Place In The Report

1. `results/generated/gtsrb/accuracy_vs_severity.png`
2. `results/generated/eurosat/accuracy_vs_severity.png`
3. `results/generated/gtsrb/best_vs_worst_confusions.png`
4. `results/generated/eurosat/best_vs_worst_confusions.png`
