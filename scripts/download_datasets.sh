#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-${DATA_ROOT:-data}}"
RAW_DIR="$DATA_ROOT/raw"
PROCESSED_DIR="$DATA_ROOT/processed"
PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${KAGGLE_BIN:-}" ] && [ -x "$PACK_DIR/.venv-kaggle-cli/bin/kaggle" ]; then
  KAGGLE_BIN="$PACK_DIR/.venv-kaggle-cli/bin/kaggle"
else
  KAGGLE_BIN="${KAGGLE_BIN:-kaggle}"
fi

has_kaggle_credentials() {
  [ -f "$HOME/.kaggle/kaggle.json" ] || \
  [ -f "$HOME/.kaggle/access_token" ] || \
  [ -n "${KAGGLE_API_TOKEN:-}" ]
}

download_competition() {
  local competition="$1"
  local target_dir="$2"

  mkdir -p "$target_dir"
  if [ -f "$target_dir/train.csv" ]; then
    echo "$competition already appears extracted."
    return 0
  fi

  if ! "$KAGGLE_BIN" competitions download "$competition" -p "$target_dir"; then
    echo "WARNING: failed to download $competition."
    echo "Open https://www.kaggle.com/competitions/$competition/rules, accept the rules, then rerun this script."
    return 0
  fi

  unzip -nq "$target_dir/$competition.zip" -d "$target_dir"
  rm -f "$target_dir/$competition.zip"
}

download_dataset() {
  local dataset="$1"
  local zip_name="$2"
  local target_dir="$3"

  mkdir -p "$target_dir"
  if [ ! -f "$target_dir/$zip_name" ]; then
    if ! "$KAGGLE_BIN" datasets download "$dataset" -p "$target_dir"; then
      echo "WARNING: failed to download $dataset."
      return 0
    fi
  else
    echo "$zip_name already exists: $target_dir/$zip_name"
  fi

  unzip -nq "$target_dir/$zip_name" -d "$target_dir"
  rm -f "$target_dir/$zip_name"
}

mkdir -p "$RAW_DIR" "$PROCESSED_DIR"

echo "[1/5] Data root: $DATA_ROOT"

echo "[2/5] Downloading PlantDoc from GitHub if absent..."
if [ ! -d "$RAW_DIR/PlantDoc-Dataset" ]; then
  git clone https://github.com/pratikkayal/PlantDoc-Dataset "$RAW_DIR/PlantDoc-Dataset"
else
  echo "PlantDoc already exists: $RAW_DIR/PlantDoc-Dataset"
fi

echo "[3/5] Kaggle availability check..."
if command -v "$KAGGLE_BIN" >/dev/null 2>&1 && has_kaggle_credentials; then
  echo "Kaggle CLI and credentials found: $KAGGLE_BIN"

  download_competition plant-pathology-2021-fgvc8 "$RAW_DIR/plant-pathology-2021-fgvc8"
  download_competition plant-pathology-2020-fgvc7 "$RAW_DIR/plant-pathology-2020-fgvc7"

  mkdir -p "$RAW_DIR/plantvillage"
  if [ ! -d "$RAW_DIR/plantvillage/PlantVillage" ] && \
     [ ! -d "$RAW_DIR/plantvillage/plantvillage" ] && \
     [ ! -d "$RAW_DIR/plantvillage/plantvillage dataset" ]; then
    download_dataset abdallahalidev/plantvillage-dataset plantvillage-dataset.zip "$RAW_DIR/plantvillage"
  else
    echo "PlantVillage already appears extracted."
  fi
else
  echo "Kaggle CLI or credentials not found."
  echo "Skipping Kaggle datasets: Plant Pathology 2021, Plant Pathology 2020, PlantVillage."
  echo "After adding credentials, rerun this script."
fi

echo "[4/5] FieldPlant note..."
cat <<EOF
FieldPlant often requires source-specific access. Download it manually if needed,
then place/extract it under:
  $DATA_ROOT/raw/FieldPlant
EOF

echo "[5/5] Done. Next:"
echo "  python scripts/check_data.py --data-root $DATA_ROOT"
