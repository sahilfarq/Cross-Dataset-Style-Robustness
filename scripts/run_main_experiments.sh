#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MIN_EPOCHS="${MIN_EPOCHS:-}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-}"
SMALL_CNN_BATCH_SIZE="${SMALL_CNN_BATCH_SIZE:-64}"
DEEP_CNN_BATCH_SIZE="${DEEP_CNN_BATCH_SIZE:-64}"
RESNET18_BATCH_SIZE="${RESNET18_BATCH_SIZE:-32}"
SEEDS=(4107 4108 4109)
DATASETS=(gtsrb eurosat)
MODELS=(small_cnn deep_cnn resnet18)
REGIMES=(clean randomized)
OUTPUT_DIR="${OUTPUT_DIR:-results/generated}"

is_complete_run() {
  local summary_path="$1"
  local dataset="$2"
  local model="$3"
  local regime="$4"
  local seed="$5"
  local batch_size="$6"
  "$PYTHON_BIN" - "$summary_path" "$dataset" "$model" "$regime" "$seed" "$batch_size" <<'PY'
import json
import sys

from src.config import MODEL_DEFAULTS

summary_path, dataset, model, regime, seed, batch_size = sys.argv[1:]
seed = int(seed)
batch_size = int(batch_size)

with open(summary_path) as handle:
    payload = json.load(handle)

config = payload["config"]
defaults = MODEL_DEFAULTS[model]
expected_epochs = defaults.epochs
expected_augmentation = "full" if regime == "randomized" else "clean"

is_valid = (
    config.get("dataset_name") == dataset
    and config.get("model_name") == model
    and config.get("regime") == regime
    and int(config.get("seed")) == seed
    and int(config.get("epochs")) == expected_epochs
    and int(config.get("batch_size")) == batch_size
    and config.get("train_limit") is None
    and config.get("val_limit") is None
    and config.get("test_limit") is None
    and config.get("run_tag") is None
    and bool(config.get("use_fake_data")) is False
    and config.get("augmentation_mode") == expected_augmentation
)
raise SystemExit(0 if is_valid else 1)
PY
}

for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    for regime in "${REGIMES[@]}"; do
      for seed in "${SEEDS[@]}"; do
        run_name="${dataset}_${model}_${regime}_seed${seed}"
        summary_path="${OUTPUT_DIR}/${run_name}_summary.json"
        checkpoint_path="checkpoints/${run_name}_best.pt"
        batch_size="$SMALL_CNN_BATCH_SIZE"
        if [[ "$model" == "deep_cnn" ]]; then
          batch_size="$DEEP_CNN_BATCH_SIZE"
        elif [[ "$model" == "resnet18" ]]; then
          batch_size="$RESNET18_BATCH_SIZE"
        fi

        if [[ -f "${summary_path}" && -f "${checkpoint_path}" && "${summary_path}" -nt "${checkpoint_path}" ]]; then
          if is_complete_run "${summary_path}" "$dataset" "$model" "$regime" "$seed" "$batch_size"; then
            echo "Skipping completed run: ${run_name}"
            continue
          fi
          echo "Re-running incomplete or calibration run: ${run_name}"
        fi

        cmd=(
          "$PYTHON_BIN" -m src.train
          --dataset "$dataset"
          --model "$model"
          --regime "$regime"
          --seed "$seed"
          --batch-size "$batch_size"
          --num-workers "$NUM_WORKERS"
        )
        if [[ -n "$MIN_EPOCHS" ]]; then
          cmd+=(--min-epochs "$MIN_EPOCHS")
        fi
        if [[ -n "$EARLY_STOPPING_PATIENCE" ]]; then
          cmd+=(--early-stopping-patience "$EARLY_STOPPING_PATIENCE")
        fi
        if [[ "$regime" == "randomized" ]]; then
          cmd+=(--augmentation-mode full)
        fi
        printf 'Running:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}"
      done
    done
  done
done
