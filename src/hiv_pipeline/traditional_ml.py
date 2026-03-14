from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import SplitIndices
from .metrics import binary_classification_metrics


@dataclass
class TraditionalOutput:
    model_name: str
    threshold: float
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    test_scores: np.ndarray


def run_traditional_ml(
    df: pd.DataFrame,
    splits: SplitIndices,
    seed: int,
    max_features: int = 30000,
) -> TraditionalOutput:
    """Train a traditional ML baseline (logistic regression on TF-IDF SMILES features)."""
    smiles = df["smiles"].values
    y = df["label"].values.astype(int)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=3,
        max_features=max_features,
    )

    X_train = vectorizer.fit_transform(smiles[splits.train])
    X_val = vectorizer.transform(smiles[splits.val])
    X_test = vectorizer.transform(smiles[splits.test])

    model = LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        random_state=seed,
        max_iter=2000,
    )
    model.fit(X_train, y[splits.train])

    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]

    best_threshold = 0.5

    return TraditionalOutput(
        model_name="LogisticRegression(TF-IDF on SMILES)",
        threshold=best_threshold,
        val_metrics=binary_classification_metrics(y[splits.val], val_scores, threshold=best_threshold),
        test_metrics=binary_classification_metrics(y[splits.test], test_scores, threshold=best_threshold),
        test_scores=test_scores,
    )
