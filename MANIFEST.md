# KGAR-Net Experiment Pack Manifest

This manifest describes the public experiment-code release.

## Included

- `src/`: PyTorch implementation of baseline classifiers and KGAR-Net.
- `scripts/`: dataset preparation, experiment runners, checkpoint re-evaluation, analysis, and complexity profiling.
- `configs/`: reusable dataset and experiment configuration templates.
- `knowledge/`: the disease-knowledge table and deterministic knowledge variants used for controls.
- `requirements.txt`, `README.md`, `.gitignore`, and `LICENSE`.

## Excluded

- Raw datasets and processed image splits.
- Manuscript source, PDF files, local writing notes, and generated manuscript figures.
- `runs/` directories with checkpoints, logs, predictions, and probability arrays.
- Local virtual environments and cache folders.
- Local machine paths and private credentials.

## Reproduction Outline

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

bash scripts/download_datasets.sh data
python scripts/prepare_processed_data.py --data-root data --knowledge-csv knowledge/disease_knowledge_template.csv
python scripts/check_data.py --data-root data

DATA_ROOT=data PYTHON_CMD=python bash scripts/run_all_experiments.sh
DATA_ROOT=data PYTHON_CMD=python bash scripts/run_focused_seed_experiments.sh
DATA_ROOT=data PYTHON_CMD=python bash scripts/run_extended_experiments.sh
python scripts/analyze_experiment_results.py
```

See `README.md` for details and dataset-license notes.
