import numpy as np
import pandas as pd
import torch

from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors
from rdkit.DataStructs import ConvertToNumpyArray

# ChemBERTa (lazy-load)
from transformers import RobertaModel, RobertaTokenizer

_chemberta_tokenizer = None
_chemberta_model = None


def _load_chemberta():
    global _chemberta_tokenizer, _chemberta_model
    if _chemberta_tokenizer is None or _chemberta_model is None:
        _chemberta_tokenizer = RobertaTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        _chemberta_model = RobertaModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        _chemberta_model.eval()


def morgan_fp(mol, radius=2, n_bits=1024):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=int)
    ConvertToNumpyArray(fp, arr)
    return arr


def maccs_fp(mol):
    fp = MACCSkeys.GenMACCSKeys(mol)  # length 167
    arr = np.zeros((fp.GetNumBits(),), dtype=int)
    ConvertToNumpyArray(fp, arr)
    return arr


def toxprint_fp(mol, n_bits=1024):
    # Placeholder: mimic ToxPrint using Morgan (replace with real toxprint when available)
    return morgan_fp(mol, radius=2, n_bits=n_bits)


def chemberta_embeddings(smiles_list, batch_size=32, device=None):
    _load_chemberta()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _chemberta_model.to(device)

    embs = []
    for i in range(0, len(smiles_list), batch_size):
        batch = smiles_list[i:i + batch_size]
        inputs = _chemberta_tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = _chemberta_model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()  # (B, 768)
        embs.append(cls)
    return np.vstack(embs)


def get_fp_df(df, method="morgan"):
    """
    Compute fingerprint/embedding features for all molecules in df (except GNN).
    Returns DataFrame with feat_* columns + Yield + label.
    """
    if method == "morgan":
        arr = np.vstack([morgan_fp(m) for m in df["mol"]])
    elif method == "maccs":
        arr = np.vstack([maccs_fp(m) for m in df["mol"]])
    elif method == "toxprint":
        arr = np.vstack([toxprint_fp(m) for m in df["mol"]])
    elif method == "chemberta":
        arr = chemberta_embeddings(df["smiles"].tolist())
    else:
        raise ValueError("get_fp_df() is for non-GNN methods. For GNN use graphs.")

    fp_df = pd.DataFrame(arr, columns=[f"feat_{i}" for i in range(arr.shape[1])])
    fp_df["Yield"] = df["Yield"].values
    fp_df["label"] = df["label"].values
    return fp_df


# --------------- Graph utilities for GNN ----------------
# Requires torch_geometric
try:
    import torch
    from torch_geometric.data import Data
except Exception:
    Data = None


MAX_ATOMIC_NUM = 30  # simple one-hot cap


def atom_one_hot(atomic_num, size=MAX_ATOMIC_NUM):
    vec = np.zeros(size, dtype=float)
    idx = min(int(atomic_num), size - 1)
    vec[idx] = 1.0
    return vec


def mol_to_graph(mol):
    """Convert RDKit Mol to PyG Data with node one-hot (atomic num) and undirected edges."""
    if Data is None:
        raise ImportError("torch_geometric is required for GNN. Install torch-geometric packages.")
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    x = np.vstack([atom_one_hot(z) for z in atoms]) if atoms else np.zeros((0, MAX_ATOMIC_NUM), dtype=float)

    e0, e1 = [], []
    for b in mol.GetBonds():
        a, bidx = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        e0 += [a, bidx]
        e1 += [bidx, a]
    if len(e0) == 0:
        edge_index = np.empty((2, 0), dtype=np.int64)
    else:
        edge_index = np.vstack([np.array(e0, dtype=np.int64), np.array(e1, dtype=np.int64)])

    return Data(
        x=torch.tensor(x, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long)
    )


def mols_to_graphs(mols):
    return [mol_to_graph(m) for m in mols]
