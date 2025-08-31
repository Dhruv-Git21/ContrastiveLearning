import os
import pandas as pd
from rdkit import Chem


def load_dataset(path: str, yield_threshold: float = 20.0) -> pd.DataFrame:
    """
    Load dataset from .xlsx or .csv with columns 'smiles' and 'Yield'.
    Adds:
      - 'mol' (RDKit Mol)
      - 'label' ('high' if Yield>=threshold else 'low')
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.lower().endswith(".xlsx") or path.lower().endswith(".xls"):
        df = pd.read_excel(path)
    elif path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError("Unsupported file format. Use .xlsx or .csv")

    if "smiles" not in df.columns or "Yield" not in df.columns:
        raise ValueError("Dataset must contain 'smiles' and 'Yield' columns")

    df["mol"] = df["smiles"].apply(Chem.MolFromSmiles)
    df = df[df["mol"].notna()].reset_index(drop=True)
    df["label"] = df["Yield"].apply(lambda y: "high" if y >= yield_threshold else "low")
    return df


def numeric_labels(label_series):
    """Convert ['high','low'] -> np.array of [1,0]."""
    import numpy as np
    return (label_series == "high").astype(int)

import torch

def edge_dropout(graph, p=0.2):
    """
    Edge dropout: Randomly remove edges with probability p.
    """
    edge_index = graph.edge_index
    num_edges = edge_index.size(1)
    mask = torch.rand(num_edges) > p  # Randomly drop edges
    new_edge_index = edge_index[:, mask]
    graph.edge_index = new_edge_index
    return graph
