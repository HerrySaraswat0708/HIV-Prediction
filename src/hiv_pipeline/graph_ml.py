from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from .data import SplitIndices
from .metrics import binary_classification_metrics


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = torch.sparse.mm(adj, x)
        x = self.lin1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = torch.sparse.mm(adj, x)
        x = self.lin2(x)
        return x.squeeze(-1)


@dataclass
class GraphOutput:
    model_name: str
    threshold: float
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    test_scores: np.ndarray


def _build_normalized_adj(features: np.ndarray, k_neighbors: int = 15) -> sp.csr_matrix:
    n_samples = features.shape[0]
    nbrs = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n_samples), metric="cosine", algorithm="brute")
    nbrs.fit(features)
    distances, indices = nbrs.kneighbors(features)

    row = np.repeat(np.arange(n_samples), indices.shape[1] - 1)
    col = indices[:, 1:].reshape(-1)
    weight = 1.0 - distances[:, 1:].reshape(-1)
    weight = np.clip(weight, 0.0, 1.0)

    adj = sp.coo_matrix((weight, (row, col)), shape=(n_samples, n_samples), dtype=np.float32)
    adj = adj.maximum(adj.transpose())
    adj = adj + sp.eye(n_samples, dtype=np.float32)

    degree = np.asarray(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(degree, -0.5, where=degree > 0)
    d_inv_sqrt[~np.isfinite(d_inv_sqrt)] = 0.0
    d_mat = sp.diags(d_inv_sqrt)

    return (d_mat @ adj @ d_mat).tocsr()


def _to_torch_sparse(matrix: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    values = torch.tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape, device=device).coalesce()


def run_graph_ml(
    df: pd.DataFrame,
    splits: SplitIndices,
    seed: int,
    epochs: int = 80,
    hidden_dim: int = 128,
    learning_rate: float = 1e-2,
    weight_decay: float = 5e-4,
    k_neighbors: int = 15,
    svd_components: int = 128,
    dropout: float = 0.2,
) -> GraphOutput:
    """Train a graph model (2-layer GCN) over a similarity graph of molecules."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    smiles = df["smiles"].values
    y = df["label"].values.astype(np.float32)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=3,
        max_features=50000,
    )

    x_train_sparse = vectorizer.fit_transform(smiles[splits.train])
    x_all_sparse = vectorizer.transform(smiles)

    n_components = max(16, min(svd_components, x_train_sparse.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    svd.fit(x_train_sparse)
    x_all = svd.transform(x_all_sparse).astype(np.float32)

    # Tiny gaussian noise helps avoid identical vectors creating disconnected structures.
    x_all += rng.normal(0.0, 1e-6, size=x_all.shape).astype(np.float32)

    adj_norm = _build_normalized_adj(x_all, k_neighbors=k_neighbors)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.tensor(x_all, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)
    adj_tensor = _to_torch_sparse(adj_norm, device=device)

    train_mask = torch.zeros(len(df), dtype=torch.bool, device=device)
    train_mask[splits.train] = True

    positives = y_tensor[train_mask].sum().item()
    negatives = train_mask.sum().item() - positives
    pos_weight = torch.tensor(max(1.0, negatives / max(positives, 1.0)), dtype=torch.float32, device=device)

    model = GCN(in_dim=x_all.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = copy.deepcopy(model.state_dict())
    best_val_auc = -1.0

    for _epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(x_tensor, adj_tensor)
        loss = criterion(logits[train_mask], y_tensor[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(x_tensor, adj_tensor)).detach().cpu().numpy()
        val_metrics = binary_classification_metrics(y[splits.val].astype(int), probs[splits.val])
        val_auc = val_metrics.get("roc_auc", float("nan"))

        if np.isfinite(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_probs = torch.sigmoid(model(x_tensor, adj_tensor)).detach().cpu().numpy()

    best_threshold = 0.5

    return GraphOutput(
        model_name="GCN(kNN similarity graph over SMILES features)",
        threshold=best_threshold,
        val_metrics=binary_classification_metrics(
            y[splits.val].astype(int), final_probs[splits.val], threshold=best_threshold
        ),
        test_metrics=binary_classification_metrics(
            y[splits.test].astype(int), final_probs[splits.test], threshold=best_threshold
        ),
        test_scores=final_probs[splits.test],
    )
