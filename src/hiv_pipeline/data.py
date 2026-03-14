from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATASET_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv"


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def ensure_hiv_dataset(
    data_dir: str | Path,
    dataset_url: str = DEFAULT_DATASET_URL,
    force_download: bool = False,
) -> Path:
    """Ensure the HIV dataset CSV exists locally and return its path."""
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / "HIV.csv"
    if csv_path.exists() and not force_download:
        return csv_path

    try:
        urlretrieve(dataset_url, csv_path)
    except URLError as exc:
        raise RuntimeError(
            f"Failed to download dataset from {dataset_url}. "
            "Please check internet access or pass a local CSV path."
        ) from exc

    return csv_path


def load_hiv_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load HIV data and return standardized columns: smiles, label."""
    df = pd.read_csv(csv_path)

    smiles_col = "smiles" if "smiles" in df.columns else None
    label_candidates = ["HIV_active", "label", "target", "y"]
    label_col: Optional[str] = next((c for c in label_candidates if c in df.columns), None)

    if smiles_col is None or label_col is None:
        raise ValueError(
            "Expected columns not found. Dataset must include a SMILES column and a label column "
            "(e.g. 'smiles' and 'HIV_active')."
        )

    standardized = pd.DataFrame(
        {
            "smiles": df[smiles_col].astype(str).str.strip(),
            "label": pd.to_numeric(df[label_col], errors="coerce"),
        }
    )
    standardized = standardized.dropna(subset=["smiles", "label"])
    standardized["label"] = standardized["label"].astype(int)

    standardized = standardized[standardized["label"].isin([0, 1])]
    standardized = standardized.drop_duplicates(subset=["smiles"]).reset_index(drop=True)

    if standardized.empty:
        raise ValueError("Dataset is empty after preprocessing.")

    return standardized


def cap_dataset_rows(df: pd.DataFrame, max_samples: Optional[int], seed: int) -> pd.DataFrame:
    if max_samples is None or max_samples >= len(df):
        return df

    sampled, _ = train_test_split(
        df,
        train_size=max_samples,
        stratify=df["label"],
        random_state=seed,
    )
    return sampled.reset_index(drop=True)


def make_splits(
    labels: np.ndarray,
    train_size: float = 0.7,
    val_size: float = 0.15,
    seed: int = 42,
) -> SplitIndices:
    """Create stratified train/val/test index splits."""
    all_idx = np.arange(len(labels))

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        all_idx,
        labels,
        train_size=train_size,
        stratify=labels,
        random_state=seed,
    )

    test_ratio = 1.0 - train_size - val_size
    if test_ratio <= 0:
        raise ValueError("train_size + val_size must be < 1.0")

    val_fraction_of_temp = val_size / (val_size + test_ratio)
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx,
        y_temp,
        train_size=val_fraction_of_temp,
        stratify=y_temp,
        random_state=seed,
    )

    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)
