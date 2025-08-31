import os
import random
import numpy as np
import torch
import torch_geometric
from torch.utils.data import TensorDataset, DataLoader
import torch
import torch.nn.functional as F

# Graph batching helpers
try:
    from torch_geometric.data import Batch
    from torch_geometric.data import DataLoader as GraphDataLoader
    PYG_AVAILABLE = True
except Exception:
    PYG_AVAILABLE = False


# ---------------- Vector datasets ----------------
def prepare_triplet_loader(fp_df, batch_size=16, num_triplets=300):
    X = fp_df.filter(like="feat_").values.astype(np.float32)
    labels = fp_df["label"].values
    high = X[labels == "high"]
    low = X[labels == "low"]

    triplets = []
    for _ in range(num_triplets):
        a = high[np.random.randint(len(high))]
        p = high[np.random.randint(len(high))]
        n = low[np.random.randint(len(low))]
        triplets.append((a, p, n))

    A = torch.tensor([t[0] for t in triplets], dtype=torch.float32)
    P = torch.tensor([t[1] for t in triplets], dtype=torch.float32)
    N = torch.tensor([t[2] for t in triplets], dtype=torch.float32)
    ds = TensorDataset(A, P, N)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def prepare_pair_loader(fp_df, batch_size=16):
    X = fp_df.filter(like="feat_").values.astype(np.float32)
    pairs = []
    for x in X:
        noise1 = np.random.normal(0, 0.01, size=x.shape)
        noise2 = np.random.normal(0, 0.01, size=x.shape)
        pairs.append((x + noise1, x + noise2))
    X1 = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    X2 = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    ds = TensorDataset(X1, X2)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


# ---------------- Graph datasets (triplet only) ----------------

# 1. Add edge dropout augmentation function (and other augmentations if needed)
import torch
import random
from torch_geometric.data import Data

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

def identity_aug(graph):
    """No-op augmentation."""
    return graph.clone()

# 2. Modify TripletGraphDataset to use augmentations
class TripletGraphDataset(torch.utils.data.Dataset):
    def __init__(self, df, num_triplets=300, augmentation_fn=edge_dropout):
        if not PYG_AVAILABLE:
            raise ImportError("torch_geometric is required for graph datasets.")
        from fingerprint_utils import mols_to_graphs
        self.graphs = mols_to_graphs(df["mol"].tolist())
        self.high_idx = df.index[df["label"] == "high"].tolist()
        self.low_idx = df.index[df["label"] == "low"].tolist()
        self.num_triplets = num_triplets
        self.augmentation_fn = augmentation_fn  # Store augmentation function

    def __len__(self):
        return self.num_triplets

    def __getitem__(self, idx):
        a_idx = random.choice(self.high_idx)
        p_idx = random.choice(self.high_idx)
        n_idx = random.choice(self.low_idx)

        # Augment the positive pairs (a and p)
        graph_a = self.augmentation_fn(self.graphs[a_idx])
        graph_p = self.augmentation_fn(self.graphs[p_idx])
        graph_n = self.graphs[n_idx]  # No augmentation for negative sample

        return graph_a, graph_p, graph_n


def _graph_triplet_collate(batch):
    # batch: list of tuples (a, p, n); each element is a PyG Data
    A_list, P_list, N_list = zip(*batch)  # tuples of Data
    A = Batch.from_data_list(list(A_list))
    P = Batch.from_data_list(list(P_list))
    N = Batch.from_data_list(list(N_list))
    return A, P, N


def graph_triplet_dataloader(dataset, batch_size=16, shuffle=True):
    if not PYG_AVAILABLE:
        raise ImportError("torch_geometric is required for graph dataloaders.")
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_graph_triplet_collate
    )

# ---- Pair dataset for InfoNCE / NT-Xent on graphs ----
class GraphPairDataset(torch.utils.data.Dataset):
    """
    Returns (g1, g2) = two augmented views of the SAME molecule graph.
    In-batch negatives come for free (other samples in the batch).
    """
    def __init__(self, df, view1_aug=edge_dropout, view2_aug=edge_dropout):
        if not PYG_AVAILABLE:
            raise ImportError("torch_geometric is required for graph datasets.")
        from fingerprint_utils import mols_to_graphs
        self.graphs = mols_to_graphs(df["mol"].tolist())
        self.view1_aug = view1_aug
        self.view2_aug = view2_aug

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        base = self.graphs[idx]
        return self.view1_aug(base), self.view2_aug(base)

# ---- Pair collate/dataloader for graphs ----
from torch_geometric.data import Batch

def _graph_pair_collate(batch):
    g1_list, g2_list = zip(*batch)  # lists of Data
    return Batch.from_data_list(list(g1_list)), Batch.from_data_list(list(g2_list))

def graph_pair_dataloader(dataset, batch_size=16, shuffle=True):
    if not PYG_AVAILABLE:
        raise ImportError("torch_geometric is required for graph dataloaders.")
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_graph_pair_collate
    )


# ---------------- Training loop ----------------
def train_contrastive(model, loader, loss_fn, epochs=50, lr=1e-3, device=None, wandb_run=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    for epoch in range(1, epochs + 1):
        total = 0.0
        for batch in loader:
            opt.zero_grad()

            # If using Triplet Margin Loss (3 graphs: anchor, positive, negative)
            if isinstance(loss_fn, torch.nn.TripletMarginLoss):
                a, p, n = batch
                if hasattr(a, "x"):  # If using PyG Data (Graph data)
                    a, p, n = a.to(device), p.to(device), n.to(device)
                    a_emb, p_emb, n_emb = model(a), model(p), model(n)
                else:
                    a, p, n = a.to(device), p.to(device), n.to(device)
                    a_emb, p_emb, n_emb = model(a), model(p), model(n)
                loss = loss_fn(a_emb, p_emb, n_emb)

            # If using InfoNCE or NTXent (2 graphs: positive and negative pairs)
            else:  # For contrastive loss (e.g., InfoNCE or NTXent)
                # Accept (x1,x2) or (x1,x2,*) batches
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    x1, x2 = batch[0], batch[1]
                else:
                    raise ValueError(f"Expected a pair batch, got type/len: {type(batch)}, {len(batch) if hasattr(batch,'__len__') else 'n/a'}")
                if hasattr(x1, "x"):  # If using PyG Data (Graph data)
                    x1, x2 = x1.to(device), x2.to(device)
                    z1, z2 = model(x1), model(x2)
                else:
                    x1, x2 = x1.to(device), x2.to(device)
                    z1, z2 = model(x1), model(x2)

                # Calculate the contrastive loss (InfoNCE or NTXent)
                loss = loss_fn(z1, z2)

            loss.backward()
            opt.step()
            total += float(loss.item())

        # Log the loss after every 10 epochs or the first epoch
        if (epoch == 1) or (epoch % 10 == 0) or (epoch == epochs):
            msg = f"Epoch {epoch:03d}/{epochs} | Loss: {total:.4f}"
            print(msg)
            if wandb_run is not None:
                wandb_run.log({"loss": total, "epoch": epoch})

    return model



# ---------------- Checkpoint helpers ----------------
def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model_state(model, path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(path, map_location=device)
    model.load_state_dict(sd)
    model.to(device)
    model.eval()
    return model
