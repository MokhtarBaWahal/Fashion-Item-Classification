"""
t-SNE visualization of the retrieval embedding space.

Encodes the retrieval eval set and plots a 2-D t-SNE projection coloured by
FashionMNIST class.

Usage:
    python scripts/visualize_embeddings.py [--backbone separable_cnn]
"""

import argparse
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from config import SEED
from data import get_retrieval_eval_dataloader
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 128
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

FASHION_LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
COLORS = matplotlib.colormaps.get_cmap("tab10")


@torch.no_grad()
def encode(model, loader):
    all_embs, all_labels = [], []
    for imgs, labels in loader:
        embs = F.normalize(model(imgs.to(DEVICE)), dim=1)
        all_embs.append(embs.cpu())
        all_labels.append(labels)
    return torch.cat(all_embs).numpy(), torch.cat(all_labels).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="separable_cnn",
                        choices=["cnn", "separable_cnn"])
    args = parser.parse_args()

    ckpt = os.path.join(CHECKPOINT_DIR, "part_b_retrieval.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError("Run scripts/train_retrieval.py first.")

    model = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    loader = get_retrieval_eval_dataloader()
    embeddings, labels = encode(model, loader)

    print(f"Running t-SNE on {len(embeddings)} embeddings …")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor("#f8f8f8")
    ax.set_facecolor("#f8f8f8")

    for cls_id, cls_name in enumerate(FASHION_LABELS):
        mask = labels == cls_id
        pts = coords[mask]
        color = COLORS(cls_id)

        # Scatter points
        ax.scatter(pts[:, 0], pts[:, 1],
                   c=[color], label=cls_name,
                   s=14, alpha=0.65, linewidths=0, zorder=3)

        # 1-sigma covariance ellipse
        if len(pts) > 2:
            mean = pts.mean(axis=0)
            cov  = np.cov(pts.T)
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            w, h  = 2 * np.sqrt(vals)   # 1-sigma axes
            ellipse = Ellipse(mean, w, h, angle=angle,
                              color=color, alpha=0.12, zorder=1)
            ax.add_patch(ellipse)
            ellipse_edge = Ellipse(mean, w, h, angle=angle,
                                   edgecolor=color, facecolor="none",
                                   linewidth=1.0, alpha=0.45, zorder=2)
            ax.add_patch(ellipse_edge)

        # Centroid label
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        ax.text(cx, cy, cls_name, fontsize=7.5, fontweight="bold",
                ha="center", va="center", color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc=color,
                          ec="none", alpha=0.85))

    ax.legend(markerscale=2.5, fontsize=8, loc="upper right",
              framealpha=0.85, edgecolor="#cccccc")
    ax.set_title("t-SNE of Retrieval Embedding Space", fontsize=13, fontweight="bold", pad=14)
    ax.axis("off")
    plt.tight_layout()
    output_path = os.path.join(PROJECT_ROOT, "report", "embedding_tsne.png")
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
