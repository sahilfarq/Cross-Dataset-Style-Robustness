# Cross-Dataset Style Robustness

Train and evaluate image classifiers on `GTSRB` and `EuroSAT` under clean and style-randomized training. Supported models: `small_cnn`, `deep_cnn`, and `resnet18`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Test

```bash
.venv/bin/python -m pytest -q
```

## Train

```bash
python -m src.train --dataset {gtsrb,eurosat} --model {small_cnn,deep_cnn,resnet18} --regime {clean,randomized}
```

Examples:

```bash
python -m src.train --dataset gtsrb --model small_cnn --regime clean
python -m src.train --dataset gtsrb --model deep_cnn --regime randomized
python -m src.train --dataset eurosat --model resnet18 --regime randomized
```

Useful flags:

- `--augmentation-mode geometric|photometric|sensor|full`
- `--severity-min FLOAT`
- `--severity-max FLOAT`
- `--no-pretrained`
- `--use-fake-data`

## Evaluate

```bash
python -m src.evaluate --dataset gtsrb --checkpoints checkpoints/*.pt
```

Outputs are written to `results/generated/<dataset>/`.

## Ablations

```bash
python -m src.ablation --dataset eurosat --model deep_cnn --modes geometric photometric sensor full
```

## Demo

```bash
python demo/app.py --checkpoints \
  checkpoints/gtsrb_small_cnn_clean_seed4107_best.pt \
  checkpoints/gtsrb_deep_cnn_randomized_seed4107_best.pt \
  checkpoints/gtsrb_resnet18_randomized_seed4107_best.pt
```

## Repo Layout

- `src/`: training, evaluation, models, and preprocessing
- `demo/`: Gradio app
- `tests/`: smoke and unit tests
- `results/`: tracked summaries and templates
- `data/` and `checkpoints/`: local assets, ignored by Git
