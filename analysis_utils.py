import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap.umap_ as umap
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression


def plot_embeddings(X2d, labels, method_name="PCA", title="Embeddings"):
    plt.figure(figsize=(6, 5))
    sns.scatterplot(x=X2d[:, 0], y=X2d[:, 1], hue=labels, palette="Set1", s=70, edgecolor='k')
    plt.title(f"{title} ({method_name})")
    plt.xlabel(f"{method_name} 1")
    plt.ylabel(f"{method_name} 2")
    plt.legend(title="Yield")
    plt.tight_layout()
    plt.grid(True)
    plt.show()


def reduce_and_plot_all(embeddings, labels, tag="Trained", method_name=""):
    # PCA
    pca = PCA(n_components=2).fit_transform(embeddings)
    plot_embeddings(pca, labels, "PCA", f"{tag} ({method_name})")
    # t-SNE
    tsne = TSNE(n_components=2, perplexity=5, random_state=42).fit_transform(embeddings)
    plot_embeddings(tsne, labels, "t-SNE", f"{tag} ({method_name})")
    # UMAP
    reducer = umap.UMAP(n_components=2, random_state=42)
    um = reducer.fit_transform(embeddings)
    plot_embeddings(um, labels, "UMAP", f"{tag} ({method_name})")


def plot_metric_heatmap(results_df, metric):
    pivot = results_df.pivot(index="Fingerprint", columns="Embedding", values=metric)
    plt.figure(figsize=(8, 5))
    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    if metric == "Davies-Bouldin":
        cmap = cmap.reversed()
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap, linewidths=0.5,
                cbar_kws={"label": metric}, annot_kws={"fontsize": 9})
    plt.title(f"{metric} Score Heatmap", fontsize=14, weight='bold')
    plt.ylabel("Fingerprint Type")
    plt.xlabel("Embedding")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def fingerprint_feature_importance(fp_df, model, n_components=5, device=None):
    """
    Fit linear regression to predict PCA-reduced embeddings from fingerprint bits.
    Returns coefficients array of shape (n_components, n_bits).
    """
    import torch
    X_bits = fp_df.filter(like="feat_").values.astype(np.float32)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        Z = model(torch.tensor(X_bits, device=device)).detach().cpu().numpy()
    pca = PCA(n_components=n_components)
    Zr = pca.fit_transform(Z)
    reg = LinearRegression()
    reg.fit(X_bits, Zr)
    coeffs = reg.coef_  # [n_components, n_bits]

    # Optional quick plot for the first component
    try:
        plt.figure(figsize=(10, 4))
        plt.bar(range(coeffs.shape[1]), coeffs[0])
        plt.title("Feature Importance for PCA Component 1")
        plt.xlabel("Fingerprint bit index")
        plt.ylabel("Linear coefficient")
        plt.tight_layout()
        plt.show()
    except Exception:
        pass
    return coeffs


def interpret_embedding_space(embeddings, labels):
    kmeans = KMeans(n_clusters=2, random_state=0)
    clusters = kmeans.fit_predict(embeddings)
    # PCA view
    p = PCA(n_components=2).fit_transform(embeddings)
    plt.figure(figsize=(6, 5))
    plt.scatter(p[:, 0], p[:, 1], c=clusters, cmap='viridis', edgecolor='k')
    plt.title("KMeans clusters (PCA projection)")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.colorbar(label="Cluster")
    plt.tight_layout()
    plt.show()
    # UMAP view
    u = umap.UMAP(n_components=2, random_state=42).fit_transform(embeddings)
    plt.figure(figsize=(6, 5))
    plt.scatter(u[:, 0], u[:, 1], c=clusters, cmap='viridis', edgecolor='k')
    plt.title("KMeans clusters (UMAP projection)")
    plt.xlabel("UMAP1"); plt.ylabel("UMAP2")
    plt.colorbar(label="Cluster")
    plt.tight_layout()
    plt.show()
    return clusters, p, u
