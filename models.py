import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Vector encoder ----------------
class LigandEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, emb_dim)
        )

    def forward(self, x):
        return self.encoder(x)


# ---------------- GNN encoder (GCN) ----------------
try:
    from torch_geometric.nn import GCNConv, global_mean_pool
    PYG_AVAILABLE = True
except Exception:
    PYG_AVAILABLE = False


class GCNEncoder(nn.Module):
    def __init__(self, node_feat_dim: int, emb_dim: int = 128):
        super().__init__()
        if not PYG_AVAILABLE:
            raise ImportError("torch_geometric is required for GCNEncoder.")
        self.conv1 = GCNConv(node_feat_dim, 256)
        self.conv2 = GCNConv(256, emb_dim)

    def forward(self, data):
        # data can be a PyG Batch with attributes x, edge_index, batch
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        emb = global_mean_pool(x, batch)  # [batch_size, emb_dim]
        return emb


# ---------------- Contrastive losses ----------------
class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, anchor, positive):
        a = F.normalize(anchor, dim=1)
        p = F.normalize(positive, dim=1)
        sim = torch.matmul(a, p.T) / self.temperature  # [B,B]
        labels = torch.arange(a.size(0), device=a.device)
        return F.cross_entropy(sim, labels)


class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        z = torch.cat([z1, z2], dim=0)  # [2B,D]
        sim = torch.matmul(z, z.T) / self.temperature
        # mask out self-similarity
        mask = torch.eye(sim.size(0), device=sim.device).bool()
        sim = sim.masked_fill(mask, -1e9)
        labels = torch.cat([torch.arange(z1.size(0)), torch.arange(z2.size(0))], dim=0).to(sim.device)
        return F.cross_entropy(sim, labels)
