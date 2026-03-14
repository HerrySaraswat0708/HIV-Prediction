from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.hiv_pipeline.data import cap_dataset_rows, ensure_hiv_dataset, load_hiv_dataframe, make_splits
from src.hiv_pipeline.graph_ml import run_graph_ml
from src.hiv_pipeline.traditional_ml import run_traditional_ml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end HIV prediction with traditional ML and Graph ML.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data directory for raw files.")
    parser.add_argument("--dataset-csv", type=Path, default=None, help="Optional local HIV CSV path.")
    parser.add_argument("--dataset-url", type=str, default=None, help="Optional HIV CSV URL override.")
    parser.add_argument("--force-download", action="store_true", help="Re-download dataset even if cached.")
    parser.add_argument("--max-samples", type=int, default=12000, help="Cap samples for faster experiments.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--graph-epochs", type=int, default=80, help="GCN training epochs.")
    parser.add_argument("--graph-hidden-dim", type=int, default=128, help="GCN hidden dimension.")
    parser.add_argument("--graph-k", type=int, default=15, help="kNN neighbors for graph construction.")
    parser.add_argument("--graph-svd-components", type=int, default=128, help="SVD components for graph features.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output directory for metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dataset_csv is not None:
        csv_path = args.dataset_csv
    else:
        kwargs = {}
        if args.dataset_url:
            kwargs["dataset_url"] = args.dataset_url
        csv_path = ensure_hiv_dataset(args.data_dir, force_download=args.force_download, **kwargs)

    df = load_hiv_dataframe(csv_path)
    df = cap_dataset_rows(df, max_samples=args.max_samples, seed=args.seed)

    splits = make_splits(df["label"].values, seed=args.seed)

    traditional = run_traditional_ml(df, splits, seed=args.seed)
    graph = run_graph_ml(
        df,
        splits,
        seed=args.seed,
        epochs=args.graph_epochs,
        hidden_dim=args.graph_hidden_dim,
        k_neighbors=args.graph_k,
        svd_components=args.graph_svd_components,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    test_predictions = pd.DataFrame(
        {
            "smiles": df.iloc[splits.test]["smiles"].values,
            "label": df.iloc[splits.test]["label"].values,
            "traditional_score": traditional.test_scores,
            "graph_score": graph.test_scores,
        }
    )
    preds_path = output_dir / "test_predictions.csv"
    test_predictions.to_csv(preds_path, index=False)

    results = {
        "dataset": {
            "path": str(csv_path),
            "num_samples": int(len(df)),
            "num_positive": int(df["label"].sum()),
            "positive_rate": float(df["label"].mean()),
        },
        "splits": {
            "train": int(len(splits.train)),
            "val": int(len(splits.val)),
            "test": int(len(splits.test)),
        },
        "traditional_ml": {
            "model": traditional.model_name,
            "threshold": traditional.threshold,
            "val_metrics": traditional.val_metrics,
            "test_metrics": traditional.test_metrics,
        },
        "graph_ml": {
            "model": graph.model_name,
            "threshold": graph.threshold,
            "val_metrics": graph.val_metrics,
            "test_metrics": graph.test_metrics,
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    latest_path = output_dir / "latest_metrics.json"
    archive_path = output_dir / f"metrics_{timestamp}.json"

    latest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    archive_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== HIV Prediction Pipeline Complete ===")
    print(f"Dataset rows: {len(df)}")
    print(f"Metrics: {latest_path}")
    print(f"Predictions: {preds_path}")
    print("Traditional ML test metrics:")
    for key, value in traditional.test_metrics.items():
        print(f"  - {key}: {value:.4f}")
    print("Graph ML test metrics:")
    for key, value in graph.test_metrics.items():
        print(f"  - {key}: {value:.4f}")


if __name__ == "__main__":
    main()
