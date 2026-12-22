#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MIN_EPOCHS="${MIN_EPOCHS:-}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DATASETS=(gtsrb eurosat)
OUTPUT_DIR="${OUTPUT_DIR:-results/generated/ablation}"

for dataset in "${DATASETS[@]}"; do
  summary_path="${OUTPUT_DIR}/${dataset}/ablation_summary.json"
  if [[ -f "${summary_path}" ]]; then
    echo "Skipping completed ablations for ${dataset}"
    continue
  fi

  cmd=(
    "$PYTHON_BIN" -m src.ablation
    --dataset "$dataset"
    --model deep_cnn
    --batch-size "$BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --modes geometric photometric sensor full
  )
  if [[ -n "$MIN_EPOCHS" ]]; then
    cmd+=(--min-epochs "$MIN_EPOCHS")
  fi
  if [[ -n "$EARLY_STOPPING_PATIENCE" ]]; then
    cmd+=(--early-stopping-patience "$EARLY_STOPPING_PATIENCE")
  fi
  printf 'Running:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
done
