"""
Retrieval examples visualization.

For a set of random query images, show the query and its top-5 nearest
neighbours from the retrieval eval set.

Usage:
    python scripts/visualize_retrieval.py [--backbone separable_cnn] [--n_queries 8]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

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


@torch.no_grad()
def build_gallery(model, loader):
    all_embs, all_imgs, all_labels = [], [], []
    for imgs, labels in loader:
        embs = F.normalize(model(imgs.to(DEVICE)), dim=1)
        all_embs.append(embs.cpu())
        all_imgs.append(imgs)
        all_labels.append(labels)
    return (
        torch.cat(all_embs),
        torch.cat(all_imgs),
        torch.cat(all_labels),
    )


def plot_retrievals(queries_idx, embeddings, images, labels, top_k=5, save_path="retrieval_examples.png"):
    fig, axes = plt.subplots(len(queries_idx), top_k + 1,
                             figsize=(2 * (top_k + 1), 2 * len(queries_idx)))

    sim = embeddings @ embeddings.T
    sim.fill_diagonal_(-float("inf"))

    for row, q_idx in enumerate(queries_idx):
        q_img = images[q_idx].squeeze().numpy()
        q_label = FASHION_LABELS[labels[q_idx].item()]

        ax = axes[row, 0]
        ax.imshow(q_img, cmap="gray")
        ax.set_title(f"Query\n{q_label}", fontsize=7)
        ax.axis("off")

        # Draw red border around query
        for spine in ax.spines.values():
            spine.set_edgecolor("red")
            spine.set_linewidth(2)

        top_idx = sim[q_idx].topk(top_k).indices
        for col, nn_idx in enumerate(top_idx, start=1):
            nn_img = images[nn_idx].squeeze().numpy()
            nn_label = FASHION_LABELS[labels[nn_idx].item()]
            correct = labels[nn_idx] == labels[q_idx]
            ax = axes[row, col]
            ax.imshow(nn_img, cmap="gray")
            ax.set_title(f"{'✓' if correct else '✗'} {nn_label}", fontsize=7,
                         color="green" if correct else "red")
            ax.axis("off")

    plt.suptitle("Query → Top-5 Nearest Neighbours", fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    print(f"Saved: {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="separable_cnn",
                        choices=["cnn", "separable_cnn"])
    parser.add_argument("--n_queries", type=int, default=8)
    args = parser.parse_args()

    ckpt = os.path.join(CHECKPOINT_DIR, "part_b_retrieval.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError("Run scripts/train_retrieval.py first.")

    model = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    loader = get_retrieval_eval_dataloader()
    embeddings, images, labels = build_gallery(model, loader)

    torch.manual_seed(SEED)
    query_indices = torch.randperm(len(labels))[:args.n_queries].tolist()
    output_path = os.path.join(PROJECT_ROOT, "report", "retrieval_examples.png")
    plot_retrievals(query_indices, embeddings, images, labels, save_path=output_path)


if __name__ == "__main__":
    main()
