"""
Metric-learning retrieval model with online batch-hard triplet mining.

Key design choices
------------------
1. Online hard-negative mining (BatchHardTripletLoss from src/losses.py)
   Random pre-sampled triplets waste gradient signal on easy pairs.
   Batch-hard mining selects the hardest positive and hardest negative for
   every anchor within each mini-batch, concentrating learning on the
   boundary cases that matter most for retrieval.
   See: Hermans et al. (2017); FaceNet (Schroff et al., 2015).

2. Class-balanced batching
   Hard mining requires that each class appears multiple times per batch.
   We use a ClassBalancedSampler that draws P classes x K images per epoch.
   (P=10 classes x K=8 images = 80-sample batches by default.)

3. Linear LR warmup (first 5 epochs)
   The pretrained backbone weights are fragile early in retrieval training.
   Ramping up from near-zero protects the feature extractor from destructive
   large gradient steps in the first few batches.

4. Recall@1 and Recall@5 evaluation
   R@1 is the primary metric; R@5 shows whether the embedding space is broadly
   organising similar items nearby even when the top-1 result is wrong.

Hyperparameter notes
--------------------
- margin=0.5  : standard for L2 on normalised embeddings (range 0-2); 0.3 was too tight
- K_IMAGES=8  : raised from 6 for richer hard pair selection per batch
- NUM_EPOCHS=30: extended from 25; hard mining converges slower than random triplets
- LR=3e-4     : lowered from 5e-4 for stability (hard mining produces larger gradient spikes)

Usage:
    python scripts/train_retrieval.py [--backbone separable_cnn]
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, Subset
from torchvision import datasets, transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from config import METRIC_TRAIN_SIZE, SEED
from data import get_retrieval_eval_dataloader
from losses import BatchHardTripletLoss
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 128
NUM_EPOCHS = 45         # augmentation needs more epochs to pay off vs no-aug baseline
LR = 3e-4               # lowered from 5e-4: more stable with hard mining (large gradient spikes)
WARMUP_EPOCHS = 5
P_CLASSES = 10          # classes per batch
K_IMAGES = 8            # raised from 6: more positives per class = richer hard pair selection
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Class-balanced sampler
# ---------------------------------------------------------------------------

class ClassBalancedSampler(Sampler):
    """
    Each iteration yields indices that give exactly P classes x K images.
    Draws without replacement within each epoch; classes are shuffled each time.
    """

    def __init__(self, labels: list, p: int, k: int, seed: int = SEED) -> None:
        self.labels = labels
        self.p = p
        self.k = k
        self.seed = seed
        from collections import defaultdict
        self.class_indices: dict = defaultdict(list)
        for idx, lbl in enumerate(labels):
            self.class_indices[lbl].append(idx)
        self.classes = list(self.class_indices.keys())

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + id(self))
        batch = []
        class_order = torch.randperm(len(self.classes), generator=g).tolist()
        for ci in class_order:
            cls = self.classes[ci]
            pool = self.class_indices[cls]
            if len(pool) < self.k:
                chosen = torch.randint(len(pool), (self.k,), generator=g).tolist()
                chosen = [pool[i] for i in chosen]
            else:
                perm = torch.randperm(len(pool), generator=g).tolist()
                chosen = [pool[i] for i in perm[:self.k]]
            batch.extend(chosen)
        return iter(batch)

    def __len__(self):
        return len(self.classes) * self.k


# ---------------------------------------------------------------------------
# Dataset: returns (image, label) pairs from the same fixed metric subset
# ---------------------------------------------------------------------------

def get_hardmining_dataloader(batch_size: int = P_CLASSES * K_IMAGES) -> DataLoader:
    """
    Wraps the same fixed FashionMNIST metric-learning subset as data.py
    but returns (image, label) pairs for online hard mining.
    Uses the same METRIC_TRAIN_SIZE and SEED as the shared protocol.
    """
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(28, padding=2),  # gentler on 28x28
        transforms.ToTensor(),
    ])
    base = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(base), generator=generator).tolist()[:METRIC_TRAIN_SIZE]
    subset = Subset(base, indices)
    labels = [int(base.targets[i]) for i in indices]

    sampler = ClassBalancedSampler(labels, p=P_CLASSES, k=K_IMAGES, seed=SEED)
    return DataLoader(subset, batch_size=batch_size, sampler=sampler, drop_last=True)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_at_k_multi(model: nn.Module, loader, ks: list) -> dict:
    """Single forward pass over eval set; returns Recall@k for all k in ks."""
    model.eval()
    all_embs, all_labels = [], []
    for imgs, labels in loader:
        embs = F.normalize(model(imgs.to(DEVICE)), dim=1)
        all_embs.append(embs.cpu())
        all_labels.append(labels)
    embeddings = torch.cat(all_embs)
    labels = torch.cat(all_labels)

    sim = embeddings @ embeddings.T
    sim.fill_diagonal_(-float("inf"))
    max_k = max(ks)
    topk_idx = sim.topk(max_k, dim=1).indices

    results = {}
    for k in ks:
        hits = sum(
            1 for i in range(len(labels))
            if (labels[topk_idx[i, :k]] == labels[i]).any()
        )
        results[k] = hits / len(labels)
    return results


# ---------------------------------------------------------------------------
# LR warmup + cosine decay scheduler
# ---------------------------------------------------------------------------

def get_lr_lambda(warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        import math
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimiser, loss_fn):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        embs = F.normalize(model(imgs), dim=1)
        loss = loss_fn(embs, labels)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimiser.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="separable_cnn",
                        choices=["cnn", "separable_cnn"])
    args = parser.parse_args()

    ckpt_a = os.path.join(CHECKPOINT_DIR, f"part_a_{args.backbone}.pt")
    if not os.path.exists(ckpt_a):
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {ckpt_a}\nRun scripts/train_classifier.py first."
        )

    print(f"\nRetrieval training")
    print(f"Backbone : {args.backbone}")
    print(f"Loss     : BatchHardTripletLoss (margin=0.5, K={K_IMAGES} per class)")
    print(f"LR       : {LR} with {WARMUP_EPOCHS}-epoch linear warmup -> cosine decay")
    print(f"Device   : {DEVICE}\n")

    model = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    state = torch.load(ckpt_a, map_location=DEVICE)
    # Strip the Part-A classification head — shape is [10, 128] but
    # Part-B embedding head expects [128, 128]. Backbone weights are kept.
    state = {k: v for k, v in state.items() if not k.startswith('head.')}
    missing, _ = model.load_state_dict(state, strict=False)
    print(f"Loaded classifier weights. Re-initialised keys: {missing}\n")

    train_loader = get_hardmining_dataloader(batch_size=P_CLASSES * K_IMAGES)
    eval_loader  = get_retrieval_eval_dataloader()

    loss_fn   = BatchHardTripletLoss(margin=0.5)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lr_lambda=get_lr_lambda(WARMUP_EPOCHS, NUM_EPOCHS),
    )

    best_recall1 = 0.0
    ckpt_b = os.path.join(CHECKPOINT_DIR, "part_b_retrieval.pt")

    for epoch in range(1, NUM_EPOCHS + 1):
        loss    = train_one_epoch(model, train_loader, optimiser, loss_fn)
        recalls = recall_at_k_multi(model, eval_loader, ks=[1, 5])
        r1, r5  = recalls[1], recalls[5]
        scheduler.step()

        if r1 > best_recall1:
            best_recall1 = r1
            torch.save(model.state_dict(), ckpt_b)

        lr_now = optimiser.param_groups[0]["lr"]
        print(f"  Epoch {epoch:02d}/{NUM_EPOCHS}  "
              f"loss={loss:.4f}  R@1={r1:.4f}  R@5={r5:.4f}  lr={lr_now:.2e}")

    print(f"\nBest Recall@1 : {best_recall1:.4f}")
    print(f"Checkpoint    : {ckpt_b}")


if __name__ == "__main__":
    torch.manual_seed(SEED)
    main()
