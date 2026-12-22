#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/report/build"
IMAGE="${LATEX_DOCKER_IMAGE:-texlive/texlive:latest}"

mkdir -p "${BUILD_DIR}"

docker run --rm \
  -v "${ROOT_DIR}:/workdir" \
  -w /workdir \
  "${IMAGE}" \
  latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -output-directory=report/build report/final_report.tex

cp "${BUILD_DIR}/final_report.pdf" "${ROOT_DIR}/report/final_report.pdf"

echo "Generated report/final_report.pdf"
