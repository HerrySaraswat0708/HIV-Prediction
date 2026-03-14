# HIV Prediction: Traditional ML + Graph ML

This project runs an end-to-end HIV activity prediction pipeline on the MoleculeNet HIV dataset.

## What it does
- Downloads (or loads) HIV CSV data.
- Preprocesses `smiles` and binary label.
- Creates stratified train/validation/test splits.
- Trains a traditional ML model:
  - Logistic Regression on character TF-IDF SMILES features.
- Trains a Graph ML model:
  - 2-layer GCN on a kNN similarity graph built from reduced SMILES features.
- Saves metrics and test predictions.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
python run_pipeline.py
```

## Common options
```powershell
python run_pipeline.py --max-samples 8000 --graph-epochs 60 --graph-k 20
python run_pipeline.py --dataset-csv data\raw\HIV.csv
python run_pipeline.py --force-download
```

## Outputs
- `results/latest_metrics.json`
- `results/metrics_YYYYMMDD_HHMMSS.json`
- `results/test_predictions.csv`

## Notes
- Default `--max-samples` is `12000` for speed. Set `--max-samples` to a larger value (or to full dataset size) for fuller training.
- If internet is unavailable, place a compatible HIV CSV locally and pass `--dataset-csv`.
