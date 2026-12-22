# Cross-Dataset Style Robustness in Image Classification

**Course:** COMP 4107B Neural Networks (Winter 2026)  
**Team:** Dewmina Silva Pulle (101265380), Sahil Sirajuddin Farooqui (101284858)  
**Version:** 1.0  
**Date:** March 2026

## Abstract

This project studies whether style-randomized training improves robustness consistently across two different image domains: traffic sign classification on GTSRB and satellite land-use classification on EuroSAT. The project compares three model families, a small CNN, a deeper CNN, and a fine-tuned ResNet-18, under both clean and randomized training regimes. The randomized regime applies deterministic label-preserving style shifts covering geometric, photometric, and sensor-style corruptions, and evaluation uses fixed corruption severities to ensure fair comparison across models and seeds. This project was intentionally reframed after instructor feedback to move away from the heavily explored MNIST setting and toward a stronger cross-domain robustness study. Final results should report clean accuracy, mean corruption accuracy, macro F1, and robustness drop across three seeds for each dataset-model-regime combination. Replace this paragraph with the final quantitative summary once the full experiment grid has completed.

## 1. Introduction

Image classifiers often perform well on in-distribution validation data but degrade when image style changes at test time. These style changes may come from blur, lighting, noise, compression, scale changes, or mild viewpoint shifts rather than semantic changes. In many practical settings, the class label should remain unchanged under these perturbations, but model behavior can still become unstable.

This project evaluates whether style-randomized training produces robustness gains that generalize across two substantially different visual domains. The first domain is traffic sign recognition, where local structure and color cues are important. The second domain is satellite land-use classification, where texture, large-scale spatial patterns, and color distribution matter more. The central goal is not to propose a new architecture, but to test whether the same training strategy improves robustness in a consistent way across both domains.

### Research Question

Are robustness gains from style-randomized training consistent across two very different image classification datasets?

### Hypotheses

1. Style-randomized training improves mean corruption accuracy on both GTSRB and EuroSAT.
2. The magnitude of the gain depends on architecture depth and pretraining.
3. Model rankings under clean and corrupted evaluation are at least partly consistent across both datasets.

### Contributions

1. A controlled cross-dataset robustness study on GTSRB and EuroSAT.
2. A comparison across three model families: `small_cnn`, `deep_cnn`, and `resnet18`.
3. A clean versus randomized training comparison with deterministic corruption benchmarks.
4. Deep-CNN ablations that isolate geometric, photometric, and sensor-style augmentation groups.

## 2. Related Work and Motivation

Prior coursework-scale robustness projects often use MNIST or MNIST-like variants because they are fast to train and easy to visualize. However, that setting is already heavily explored, especially for background changes, noise, and simple corruption variants. After instructor feedback, this project pivoted toward a cross-domain setting that better supports novelty through experimental design rather than through a custom architecture.

The motivation behind the final design is straightforward. If style-randomized training only helps in one narrow domain, the conclusion is limited. If the same trend appears for both traffic signs and satellite imagery, then the result is more convincing and more useful. This makes the project stronger scientifically because the central claim depends on consistency across domains rather than a single-dataset improvement.

Add a short citation-backed paragraph here on:

- prior work on robustness under common corruptions
- the GTSRB benchmark
- the EuroSAT benchmark
- ResNet as the pretrained reference model

## 3. Datasets

### 3.1 GTSRB

GTSRB is a 43-class traffic sign classification dataset. It is a suitable testbed for style robustness because signs are affected by blur, exposure changes, compression, and mild geometric variation while preserving their semantic category.

### 3.2 EuroSAT

EuroSAT is a 10-class satellite land-use dataset. It provides a visually different domain from traffic signs and is useful for testing whether style-robust training transfers to texture-heavy, scene-level classification tasks.

### 3.3 Preprocessing

Both datasets are standardized to `96 x 96` RGB inputs. Images are converted to tensors and normalized with ImageNet mean and standard deviation. The same base preprocessing is used for validation, test, evaluation, and demo inference to avoid train-test mismatches.

### 3.4 Dataset Summary

| Dataset | Classes | Input | Split Strategy | Main Relevance |
| --- | --- | --- | --- | --- |
| GTSRB | 43 | `96 x 96 RGB` | Official train/test split, validation split from train | Object-centric traffic sign classification |
| EuroSAT | 10 | `96 x 96 RGB` | Deterministic train/val/test split | Scene-level remote sensing classification |

## 4. Methods

### 4.1 Training Regimes

The project decouples architecture from training regime:

- `clean`: standard resized and normalized training images
- `randomized`: on-the-fly label-preserving style randomization during training

This separation is important because it isolates the effect of the training regime from the effect of model capacity.

### 4.2 Style Shift Design

The randomized training regime applies three corruption groups:

- `geometric`: mild rotation, translation, and scale changes
- `photometric`: blur, Gaussian noise, brightness/contrast/saturation changes, hue shifts, and temperature shifts
- `sensor`: JPEG compression and downsample-upsample degradation

Training-time corruption severity is sampled continuously in the range `[0.0, 0.8]`. Evaluation uses fixed severities `{0.2, 0.4, 0.6, 0.8}` and cached corruption sets so that every model is tested on the same corrupted inputs.

### 4.3 Model Architectures

| Model | Architecture Summary | Normalization / Regularization | Approx. Trainable Parameters |
| --- | --- | --- | --- |
| `small_cnn` | 3 convolution blocks with ReLU and max-pooling, followed by a linear head | Input normalization only | 98,795 |
| `deep_cnn` | 5 convolution blocks with batch normalization, dropout, and global average pooling | Batch norm and dropout | 797,035 |
| `resnet18` | Fully fine-tuned ImageNet-pretrained ResNet-18 with replaced classifier layer | Pretrained initialization, standard weight decay | 11,198,571 |

### 4.4 Comparison Logic

- `small_cnn` provides a lightweight baseline with limited representational depth.
- `deep_cnn` tests whether a stronger custom architecture is more robust under the same training regime.
- `resnet18` tests whether pretraining changes the robustness pattern.

## 5. Experimental Design

### 5.1 Main Grid

The main experiment grid is:

- datasets: `gtsrb`, `eurosat`
- models: `small_cnn`, `deep_cnn`, `resnet18`
- regimes: `clean`, `randomized`

This produces 12 main configurations. Each configuration should be run with 3 seeds: `4107`, `4108`, and `4109`.

### 5.2 Ablation Study

To keep scope manageable, ablations are limited to `deep_cnn` and run with one seed per dataset. The compared modes are:

- `geometric`
- `photometric`
- `sensor`
- `full`

### 5.3 Metrics

The main reported metrics are:

- clean accuracy
- corrupted accuracy at each severity
- mean corruption accuracy
- macro F1
- robustness drop = clean accuracy minus mean corruption accuracy

## 6. Implementation and Reproducibility

The project is implemented in PyTorch with a shared training, evaluation, and inference pipeline. The main CLI entrypoints are:

```bash
python -m src.train --dataset {gtsrb,eurosat} --model {small_cnn,deep_cnn,resnet18} --regime {clean,randomized}
python -m src.evaluate --dataset {gtsrb,eurosat} --checkpoints ...
python -m src.ablation --dataset {gtsrb,eurosat} --model deep_cnn --modes geometric photometric sensor full
python demo/app.py --checkpoints ...
```

For reproducibility, use the helper scripts in `scripts/`:

- `scripts/run_main_experiments.sh`
- `scripts/run_evaluations.sh`
- `scripts/run_ablations.sh`

Document the exact software versions used for the final runs in this section once training is complete.

## 7. Results

Populate this section after the full experiment grid has finished. The generated CSV files under `results/generated/` can be copied directly into the tables below.

### 7.1 GTSRB Main Results

Source files:

- `results/generated/gtsrb/dataset_model_summary.csv`
- `results/generated/gtsrb/ranking_table.csv`

| Model | Regime | Clean Accuracy (mean +/- std) | Mean Corruption Accuracy (mean +/- std) | Macro F1 (mean +/- std) | Robustness Drop (mean +/- std) |
| --- | --- | --- | --- | --- | --- |
| Small CNN | Clean | TODO | TODO | TODO | TODO |
| Small CNN | Randomized | TODO | TODO | TODO | TODO |
| Deep CNN | Clean | TODO | TODO | TODO | TODO |
| Deep CNN | Randomized | TODO | TODO | TODO | TODO |
| ResNet-18 | Clean | TODO | TODO | TODO | TODO |
| ResNet-18 | Randomized | TODO | TODO | TODO | TODO |

### 7.2 EuroSAT Main Results

Source files:

- `results/generated/eurosat/dataset_model_summary.csv`
- `results/generated/eurosat/ranking_table.csv`

| Model | Regime | Clean Accuracy (mean +/- std) | Mean Corruption Accuracy (mean +/- std) | Macro F1 (mean +/- std) | Robustness Drop (mean +/- std) |
| --- | --- | --- | --- | --- | --- |
| Small CNN | Clean | TODO | TODO | TODO | TODO |
| Small CNN | Randomized | TODO | TODO | TODO | TODO |
| Deep CNN | Clean | TODO | TODO | TODO | TODO |
| Deep CNN | Randomized | TODO | TODO | TODO | TODO |
| ResNet-18 | Clean | TODO | TODO | TODO | TODO |
| ResNet-18 | Randomized | TODO | TODO | TODO | TODO |

### 7.3 Cross-Dataset Ranking

Use the two ranking tables to summarize whether the same model-regime pair performs best across both datasets.

| Dataset | Best Clean Configuration | Best Robust Configuration | Main Observation |
| --- | --- | --- | --- |
| GTSRB | TODO | TODO | TODO |
| EuroSAT | TODO | TODO | TODO |

### 7.4 Ablation Summary

Source files:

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

### 7.5 Figures To Include

Insert the following figures into the final PDF:

1. `results/generated/gtsrb/accuracy_vs_severity.png`
2. `results/generated/eurosat/accuracy_vs_severity.png`
3. `results/generated/gtsrb/best_vs_worst_confusions.png`
4. `results/generated/eurosat/best_vs_worst_confusions.png`

## 8. Discussion

Use this section to answer the research question directly.

Points to cover:

- Did randomized training improve robustness on both datasets?
- Was the gain larger for some architectures than others?
- Did pretraining help clean accuracy, robustness, or both?
- Were the rankings consistent across GTSRB and EuroSAT, or did domain-specific effects appear?

## 9. Limitations

Suggested limitations to discuss:

- only two datasets were studied
- corruption design was hand-chosen rather than learned
- multi-seed runs may still be limited by compute budget
- the demo covers GTSRB only
- robustness was measured under synthetic style shifts rather than real deployment shifts

## 10. Conclusion

Summarize whether the project supports the claim that randomized style training improves robustness consistently across domains. This conclusion should refer back to the research question, the two datasets, and the observed architecture effects.

## 11. Team Contributions

Fill this section with a short, concrete breakdown of responsibilities. Keep it factual and specific. Example categories:

- data pipeline and preprocessing
- augmentation implementation
- model implementation and training
- evaluation and plotting
- report writing and demo integration

## 12. Reproducibility Appendix

Include the exact commands used for the final runs. The recommended workflow is:

```bash
./scripts/run_main_experiments.sh
./scripts/run_evaluations.sh
./scripts/run_ablations.sh
.venv/bin/python -m pytest -q
```

Note any deviations from the default seeds, epochs, or pretrained settings here.

## References

Add the final bibliography here. At minimum, cite:

- GTSRB
- EuroSAT
- ResNet
- one or two robustness / corruption benchmark papers
