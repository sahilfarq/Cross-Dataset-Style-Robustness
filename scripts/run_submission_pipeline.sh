#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

"${ROOT_DIR}/scripts/run_main_experiments.sh"
"${ROOT_DIR}/scripts/run_evaluations.sh"
"${ROOT_DIR}/scripts/run_ablations.sh"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/populate_submission_artifacts.py"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/verify_demo_setup.py"
bash "${ROOT_DIR}/scripts/render_report_pdf.sh"
