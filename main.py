import os
import argparse
import numpy as np
import pandas as pd
import torch

# Optional: Weights & Biases
try:
    import wandb
    WANDB_AVAILABLE = True
except Exception:
    WANDB_AVAILABLE = False

from data_utils import load_dataset, numeric_labels, edge_dropout
from fingerprint_utils import get_fp_df, mols_to_graphs
from models import LigandEncoder, GCNEncoder, InfoNCELoss, NTXentLoss
from train import (
    prepare_triplet_loader,
    prepare_pair_loader,
    TripletGraphDataset,
    graph_triplet_dataloader,
    train_contrastive,
    GraphPairDataset, 
    graph_pair_dataloader,
    save_model,
    load_model_state,
)
from evaluate import evaluate_clustering, gnn_embeddings, vector_embeddings, raw_graph_features
from analysis_utils import plot_metric_heatmap, reduce_and_plot_all, interpret_embedding_space, fingerprint_feature_importance

data_file_path = "Ni_dataset.xlsx"

def parse_args():
    parser = argparse.ArgumentParser(description="Contrastive learning for molecular embeddings")
    parser.add_argument("--data", type=str, default=data_file_path, help="Path to dataset (xlsx or csv)")
    parser.add_argument("--yield_threshold", type=float, default=20.0, help="High/low yield threshold")
    parser.add_argument("--fingerprint", type=str, default="all",
                        choices=["morgan", "maccs", "toxprint", "chemberta", "gnn", "all"],
                        help="Fingerprint method or 'all'")
    parser.add_argument("--loss", type=str, default="all",
                        choices=["triplet", "infonce", "ntxent", "all"],
                        help="Contrastive loss or 'all'")
    parser.add_argument("--emb_dim", type=int, default=128, help="Output embedding dimension")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_train", action="store_true", help="Skip training and try to load checkpoints")
    parser.add_argument("--do_eval", action="store_true", help="Run clustering evaluation")
    parser.add_argument("--do_analysis", action="store_true", help="Run plots/interpretation")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument("--results_csv", type=str, default="results_clustering.csv", help="Where to save results table")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging (requires wandb)")
    return parser.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_losses(loss_arg):
    if loss_arg == "all":
        return ["triplet", "infonce", "ntxent"]
    return [loss_arg]


def pick_methods(fp_arg):
    if fp_arg == "all":
        return ["morgan", "maccs", "toxprint", "chemberta", "gnn"]
    return [fp_arg]


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # W&B
    run = None
    if args.wandb and WANDB_AVAILABLE:
        run = wandb.init(project="ChemContrastive", config=vars(args), reinit=True)
    elif args.wandb and not WANDB_AVAILABLE:
        print("wandb not installed; proceeding without logging.")

    # Load dataset and label
    df = load_dataset(args.data, yield_threshold=args.yield_threshold)
    y_num = numeric_labels(df["label"].values)  # 0/1

    methods = pick_methods(args.fingerprint)
    losses = pick_losses(args.loss)

    results = []
    raw_done = set()
    raw_plotted = set()

    for method in methods:
        print(f"\n=== Fingerprint: {method.upper()} ===")

        # Prepare features (for non-GNN)
        if method != "gnn":
            fp_df = get_fp_df(df, method=method)
            X = fp_df.filter(like="feat_").values.astype(np.float32)
            in_dim = X.shape[1]

            # Baseline raw eval (once per method)
            if args.do_eval and method not in raw_done:
                sil, ch, db = evaluate_clustering(X, y_num)
                results.append({
                    "Fingerprint": method, "Embedding": "raw",
                    "Silhouette": sil, "Calinski-Harabasz": ch, "Davies-Bouldin": db
                })
                raw_done.add(method)
            
             # --- NEW: raw plots for vector features ---
            if args.do_analysis and method not in raw_plotted:
                reduce_and_plot_all(embeddings=X,
                                    labels=df["label"].values,
                                    tag="Raw",
                                    method_name=f"{method}-raw")
                raw_plotted.add(method)

        else:
            # GNN uses graphs rather than fixed vectors
            graphs = mols_to_graphs(df["mol"].tolist())
            in_dim = graphs[0].num_node_features if len(graphs) > 0 else 0

            # --- NEW: raw eval & plots for GNN using pooled node features ---
            if len(graphs) > 0:
                Xg_raw = raw_graph_features(graphs, pool="mean")  # simple 'raw' graph feature
                if args.do_eval and method not in raw_done:
                    sil, ch, db = evaluate_clustering(Xg_raw, y_num)
                    results.append({"Fingerprint": method, "Embedding": "raw",
                                    "Silhouette": sil, "Calinski-Harabasz": ch, "Davies-Bouldin": db})
                    raw_done.add(method)

                if args.do_analysis and method not in raw_plotted:
                    reduce_and_plot_all(embeddings=Xg_raw,
                                        labels=df["label"].values,
                                        tag="Raw",
                                        method_name="gnn-raw")
                    raw_plotted.add(method)

        for loss_name in losses:
            # Skip pair-based losses for GNN unless you implement graph augmentations
            # if method == "gnn" and loss_name in ["infonce", "ntxent"]:
            #     print(f"Skipping {loss_name} for GNN (no graph augmentations implemented).")
            #     continue

            print(f"\n-> Training/Evaluating: {method}-{loss_name}")

            # Build dataloaders
            if method != "gnn":
                if loss_name == "triplet":
                    loader = prepare_triplet_loader(fp_df, batch_size=args.batch_size)
                    model = LigandEncoder(in_dim=in_dim, emb_dim=args.emb_dim)
                    loss_fn = torch.nn.TripletMarginLoss(margin=1.0)
                elif loss_name == "infonce":
                    loader = prepare_pair_loader(fp_df, batch_size=args.batch_size)
                    model = LigandEncoder(in_dim=in_dim, emb_dim=args.emb_dim)
                    loss_fn = InfoNCELoss(temperature=0.07)
                else:  # ntxent
                    loader = prepare_pair_loader(fp_df, batch_size=args.batch_size)
                    model = LigandEncoder(in_dim=in_dim, emb_dim=args.emb_dim)
                    loss_fn = NTXentLoss(temperature=0.07)
            else:
                # GNN + triplet
                if loss_name == "triplet":
                    gds = TripletGraphDataset(df, num_triplets=max(300, len(df)))  # or your chosen count
                    loader = graph_triplet_dataloader(gds, batch_size=args.batch_size, shuffle=True)
                    model = GCNEncoder(node_feat_dim=in_dim, emb_dim=args.emb_dim)
                    loss_fn = torch.nn.TripletMarginLoss(margin=1.0)

                elif loss_name in ["infonce", "ntxent"]:
                    # NEW: pair dataset with augmentations
                    gds = GraphPairDataset(
                        df,
                        view1_aug=lambda g: edge_dropout(g, p=0.2),
                        view2_aug=lambda g: edge_dropout(g, p=0.2),
                    )
                    loader = graph_pair_dataloader(gds, batch_size=args.batch_size, shuffle=True)
                    model = GCNEncoder(node_feat_dim=in_dim, emb_dim=args.emb_dim)
                    loss_fn = InfoNCELoss(temperature=0.07) if loss_name == "infonce" else NTXentLoss(temperature=0.07)
                
                else:
                    raise ValueError(f"Unknown loss for gnn: {loss_name}")

            # Train / Load
            ckpt_path = os.path.join(args.save_dir, f"{method}_{loss_name}.pth")
            if args.no_train and os.path.exists(ckpt_path):
                load_model_state(model, ckpt_path, device=device)
                model.eval()
                print(f"Loaded checkpoint: {ckpt_path}")
            else:
                model = train_contrastive(
                    model=model,
                    loader=loader,
                    loss_fn=loss_fn,
                    epochs=args.epochs,
                    lr=args.lr,
                    device=device,
                    wandb_run=run
                )
                save_model(model, ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

            # Evaluate
            if args.do_eval:
                if method != "gnn":
                    embeds = vector_embeddings(model, X, device=device)
                else:
                    embeds = gnn_embeddings(model, graphs, device=device, batch_size=64)
                sil, ch, db = evaluate_clustering(embeds, y_num)
                results.append({
                    "Fingerprint": method, "Embedding": loss_name,
                    "Silhouette": sil, "Calinski-Harabasz": ch, "Davies-Bouldin": db
                })
                if run:
                    run.log({
                        f"{method}_{loss_name}_silhouette": sil,
                        f"{method}_{loss_name}_calinski": ch,
                        f"{method}_{loss_name}_davies_bouldin": db
                    })

            # Optional analysis
            if args.do_analysis:
                if method != "gnn":
                    reduce_and_plot_all(embeddings=embeds if args.do_eval else vector_embeddings(model, X, device),
                                        labels=df["label"].values,
                                        tag="Trained",
                                        method_name=f"{method}-{loss_name}")
                    # Feature importance on vector fingerprints only
                    try:
                        coeffs = fingerprint_feature_importance(fp_df, model, n_components=5, device=device)
                    except Exception as e:
                        print(f"Feature importance failed: {e}")
                else:
                    # Interpret GNN embedding space
                    try:
                        Z = embeds if args.do_eval else gnn_embeddings(model, graphs, device=device, batch_size=64)
                        interpret_embedding_space(Z, df["label"].values)
                    except Exception as e:
                        print(f"GNN interpretation failed: {e}")

    # Save & show results
    if len(results) > 0:
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(by=["Fingerprint", "Embedding"])
        print("\n📊 Evaluation summary:")
        print(results_df.to_markdown(index=False))
        results_df.to_csv(args.results_csv, index=False)
        # Heatmaps for quick glance
        for metric in ["Silhouette", "Calinski-Harabasz", "Davies-Bouldin"]:
            try:
                plot_metric_heatmap(results_df, metric)
            except Exception as e:
                print(f"Heatmap for {metric} failed: {e}")
        if run:
            run.log({"results_table": wandb.Table(dataframe=results_df)})

    if run:
        run.finish()


if __name__ == "__main__":
    main()
