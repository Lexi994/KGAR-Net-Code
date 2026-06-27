# KGAR-Net

Official experiment code for **Knowledge-Guided Attribute Reasoning for Plant Leaf Disease Recognition**.

KGAR-Net augments visual plant-disease classifiers with a structured disease-knowledge table. The code supports baseline visual encoders and KGAR-Net variants for PlantDoc, Plant Pathology 2020/2021, and PlantVillage-style experiments.

## Repository Contents

```text
configs/      Dataset and default experiment configuration files
knowledge/    Disease-knowledge table and deterministic knowledge variants
scripts/      Dataset preparation, experiment runners, and analysis utilities
src/          PyTorch datasets, models, losses, utilities, and training entry point
```

The manuscript source, PDF files, local writing notes, raw datasets, processed splits, checkpoints, per-run logs, and local virtual environments are intentionally excluded from GitHub.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA training, install the PyTorch build that matches your driver before installing the remaining dependencies. The helper below uses the CUDA 12.1 wheel index:

```bash
bash scripts/setup_env.sh
```

## Data

The scripts expect a data root with this layout:

```text
data/
  raw/
    PlantDoc-Dataset/
    plant-pathology-2020-fgvc7/
    plant-pathology-2021-fgvc8/
    plantvillage/
  processed/
    plantdoc/
    plant_pathology_2020/
    plant_pathology_2021/
    plantvillage/
```

Download public datasets where licensing permits:

```bash
bash scripts/download_datasets.sh data
python scripts/prepare_processed_data.py \
  --data-root data \
  --knowledge-csv knowledge/disease_knowledge_template.csv
python scripts/check_data.py --data-root data
```

Kaggle competitions require an authenticated local Kaggle CLI and acceptance of the relevant competition rules.

## Quick Start

Run the smallest PlantDoc baseline/KGAR closed loop:

```bash
bash scripts/run_all.sh data
```

Run the full seed-42 experiment suite:

```bash
DATA_ROOT=data PYTHON_CMD=python bash scripts/run_all_experiments.sh
```

Run the focused 3-seed confirmation experiments:

```bash
DATA_ROOT=data PYTHON_CMD=python bash scripts/run_focused_seed_experiments.sh
```

Run the extended experiment set:

```bash
DATA_ROOT=data PYTHON_CMD=python bash scripts/run_extended_experiments.sh
```

Every completed run writes:

```text
runs/<experiment>/
  args.json
  history.csv
  best.pt
  last.pt
  test_metrics.json
  test_predictions.json
  test_outputs.npz
```

`runs/` is ignored by Git because checkpoints and probability arrays are large.

## Analysis

Regenerate summary CSV files and table rows from available run outputs:

```bash
python scripts/analyze_experiment_results.py
python scripts/compute_complexity.py
```

Regenerate local figure/table artifacts from available outputs:

```bash
python scripts/generate_paper_assets.py
```

## Current Evidence Boundary

The public repository contains experiment code and knowledge tables only. It does not include manuscript files, raw images, processed datasets, trained checkpoints, logs, or probability arrays. New results should only be reported when the corresponding run directory contains `test_metrics.json` and the exported prediction files.

## Data Availability

This repository is intended for the code-availability link in the manuscript. Public datasets must be downloaded from their original providers, and their use is governed by the corresponding dataset licenses and competition rules.

## License

Code is released under the MIT License. Dataset use is governed by the licenses and terms of the original dataset providers.
