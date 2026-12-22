#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=(gtsrb eurosat)
OUTPUT_DIR="${OUTPUT_DIR:-results/generated}"

for dataset in "${DATASETS[@]}"; do
  summary_path="${OUTPUT_DIR}/${dataset}/evaluation_summary.json"
  if [[ -f "${summary_path}" ]]; then
    echo "Skipping completed evaluation for ${dataset}"
    continue
  fi

  checkpoints=()
  while IFS= read -r checkpoint; do
    checkpoints+=("$checkpoint")
  done < <(find checkpoints -maxdepth 1 -type f -name "${dataset}_*_best.pt" ! -name "*_ablation_*" | sort)

  if [[ "${#checkpoints[@]}" -eq 0 ]]; then
    echo "No checkpoints found for ${dataset}. Run training first." >&2
    exit 1
  fi

  cmd=("$PYTHON_BIN" -m src.evaluate --dataset "$dataset" --checkpoints "${checkpoints[@]}")
  printf 'Running:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
done
