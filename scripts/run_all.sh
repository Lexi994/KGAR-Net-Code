#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA_ROOT="${1:-${DATA_ROOT:-data}}"

PYTHON_CMD=(python)
if [[ "${CONDA_DEFAULT_ENV:-}" == "sy0508" ]]; then
  PYTHON_CMD=(python)
elif command -v conda >/dev/null 2>&1 && conda env list | awk '{print $1}' | grep -qx "sy0508"; then
  PYTHON_CMD=(conda run -n sy0508 python)
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON_CMD=(.venv/bin/python)
fi

"${PYTHON_CMD[@]}" src/train.py \
  --model baseline \
  --dataset-type imagefolder \
  --train-dir "$DATA_ROOT/processed/plantdoc/train" \
  --val-dir "$DATA_ROOT/processed/plantdoc/val" \
  --test-dir "$DATA_ROOT/processed/plantdoc/test" \
  --backbone resnet50 \
  --epochs 30 \
  --batch-size 32 \
  --output-dir runs/plantdoc_resnet50_baseline

"${PYTHON_CMD[@]}" src/train.py \
  --model kgar \
  --dataset-type imagefolder \
  --train-dir "$DATA_ROOT/processed/plantdoc/train" \
  --val-dir "$DATA_ROOT/processed/plantdoc/val" \
  --test-dir "$DATA_ROOT/processed/plantdoc/test" \
  --knowledge-csv knowledge/disease_knowledge_template.csv \
  --backbone resnet50 \
  --epochs 30 \
  --batch-size 32 \
  --output-dir runs/plantdoc_resnet50_kgar
