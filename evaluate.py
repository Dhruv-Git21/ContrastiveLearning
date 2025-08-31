import numpy as np
import torch
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
# from evaluate import evaluate_clustering, gnn_embeddings, vector_embeddings, raw_graph_features


# PyG batching to embed graphs
try:
    from torch_geometric.data import Batch
    from torch_geometric.data import DataLoader as GraphDataLoader
    PYG_AVAILABLE = True
except Exception:
    PYG_AVAILABLE = False


def evaluate_clustering(embeddings: np.ndarray, labels_numeric: np.ndarray):
    sil = silhouette_score(embeddings, labels_numeric)
    ch = calinski_harabasz_score(embeddings, labels_numeric)
    db = davies_bouldin_score(embeddings, labels_numeric)
    return sil, ch, db


def vector_embeddings(model, X_np: np.ndarray, device=None, batch_size: int = 256):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    Z = []
    with torch.no_grad():
        for i in range(0, X_np.shape[0], batch_size):
            xb = torch.tensor(X_np[i:i + batch_size], dtype=torch.float32, device=device)
            zb = model(xb).detach().cpu().numpy()
            Z.append(zb)
    return np.vstack(Z)


def gnn_embeddings(model, graphs, device=None, batch_size: int = 64):
    if not PYG_AVAILABLE:
        raise ImportError("torch_geometric required for GNN embeddings.")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    Z = []
    loader = GraphDataLoader(graphs, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            zb = model(batch).detach().cpu().numpy()
            Z.append(zb)
    return np.vstack(Z)

import numpy as np

def raw_graph_features(graphs, pool: str = "mean"):
    """
    Create 'raw' graph-level features by pooling initial node features (x).
    Returns np.ndarray of shape [num_graphs, node_feat_dim].
    """
    outs = []
    for g in graphs:
        if g.x is None or g.x.numel() == 0:
            # fallback: empty node features -> zeros
            from torch import zeros
            d = 0 if g.x is None else g.x.size(-1)
            v = zeros(d)
        else:
            if pool == "mean":
                v = g.x.mean(dim=0)
            elif pool == "sum":
                v = g.x.sum(dim=0)
            else:
                raise ValueError("pool must be 'mean' or 'sum'")
        outs.append(v.detach().cpu().numpy())
    return np.vstack(outs) if len(outs) > 0 else np.zeros((0, 0), dtype=float)
