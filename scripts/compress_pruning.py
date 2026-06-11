"""
Magnitude-based unstructured pruning of the retrieval model.

Method: global L1 unstructured pruning (torch.nn.utils.prune).
Rationale: L1-magnitude pruning is a standard baseline that zeroes the
smallest-magnitude weights globally, imposing minimal implementation overhead
while providing a clean sparsity/quality tradeoff curve.

Evaluates Recall@1 and FLOPs (via sparsity-adjusted estimate) at multiple
sparsity levels.

Usage:
    python scripts/compress_pruning.py [--backbone separable_cnn]
"""

import argparse
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from config import SEED
from data import get_retrieval_eval_dataloader
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 128
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
SPARSITY_LEVELS = [0.0, 0.3, 0.5, 0.7, 0.9]


# ---------------------------------------------------------------------------
# Recall@1
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_at_1(model: nn.Module, loader) -> float:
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
    top1 = sim.argmax(dim=1)
    return (labels[top1] == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Parameter / sparsity counters
# ---------------------------------------------------------------------------

def count_nonzero_params(model: nn.Module) -> int:
    total = 0
    for _, param in model.named_parameters():
        if "weight" in _:
            total += int(param.ne(0).sum().item())
        else:
            total += param.numel()
    return total


def count_total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def effective_flops(model: nn.Module, base_flops: int, base_params: int) -> int:
    """Approximate FLOPs scaled by surviving weight fraction."""
    nz = count_nonzero_params(model)
    total = count_total_params(model)
    return int(base_flops * nz / max(total, 1))


# ---------------------------------------------------------------------------
# Pruning helpers
# ---------------------------------------------------------------------------

def apply_global_l1_unstructured(model: nn.Module, amount: float) -> nn.Module:
    """Apply global L1-unstructured pruning to all Conv2d and Linear weights."""
    params_to_prune = [
        (m, "weight")
        for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    return model


def remove_prune_reparameterisation(model: nn.Module) -> nn.Module:
    """Make pruning permanent (remove the mask hooks)."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            try:
                prune.remove(m, "weight")
            except ValueError:
                pass
    return model


# ---------------------------------------------------------------------------
# Fine-tune after pruning (one epoch, lightweight)
# ---------------------------------------------------------------------------

def finetune_one_epoch(model, loader, optimiser):
    model.train()
    triplet_fn = nn.TripletMarginLoss(margin=0.5, p=2)
    total_loss = 0.0
    for anchor, positive, negative in loader:
        anchor, positive, negative = (
            anchor.to(DEVICE), positive.to(DEVICE), negative.to(DEVICE)
        )
        ea = F.normalize(model(anchor), dim=1)
        ep = F.normalize(model(positive), dim=1)
        en = F.normalize(model(negative), dim=1)
        loss = triplet_fn(ea, ep, en)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * anchor.size(0)
    return total_loss / len(loader.dataset)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="separable_cnn",
                        choices=["cnn", "separable_cnn"])
    parser.add_argument("--finetune_epochs", type=int, default=5,
                        help="Epochs of fine-tuning after each pruning step (default 5: 3 was insufficient for >50%% sparsity recovery)")
    args = parser.parse_args()

    ckpt_b = os.path.join(CHECKPOINT_DIR, "part_b_retrieval.pt")
    if not os.path.exists(ckpt_b):
        raise FileNotFoundError("Run scripts/train_retrieval.py first.")

    eval_loader = get_retrieval_eval_dataloader()

    # Lazy import for metric dataloader (only needed if fine-tuning)
    from config import METRIC_BATCH_SIZE
    from data import get_metric_dataloader
    train_loader = get_metric_dataloader("triplet", batch_size=METRIC_BATCH_SIZE)

    # Baseline (no pruning)
    base_model = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    base_model.load_state_dict(torch.load(ckpt_b, map_location=DEVICE))

    base_recall = recall_at_1(base_model, eval_loader)
    base_params = count_total_params(base_model)

    # Rough base FLOPs (reuse the same counter from classifier training)
    from train_classifier import count_flops
    base_flops = count_flops(base_model)

    print(f"\nPruning analysis  (backbone: {args.backbone})")
    print(f"Baseline  Recall@1={base_recall:.4f}  params={base_params:,}  FLOPs={base_flops:,}\n")
    print(f"{'Sparsity':>10} {'Recall@1':>10} {'Nonzero params':>16} {'Est. FLOPs':>14} {'R@1 drop':>10}")
    print("-" * 64)

    results = []
    for sparsity in SPARSITY_LEVELS:
        model = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_b, map_location=DEVICE))

        if sparsity > 0:
            apply_global_l1_unstructured(model, amount=sparsity)

            if args.finetune_epochs > 0:
                optimiser = torch.optim.Adam(model.parameters(), lr=2e-4)
                for _ in range(args.finetune_epochs):
                    finetune_one_epoch(model, train_loader, optimiser)

            remove_prune_reparameterisation(model)

        recall = recall_at_1(model, eval_loader)
        nz = count_nonzero_params(model)
        est_flops = effective_flops(model, base_flops, base_params)
        drop = recall - base_recall   # negative = worse than baseline

        print(f"{sparsity:>10.0%} {recall:>10.4f} {nz:>16,} {est_flops:>14,} {drop:>+10.4f}")
        results.append((sparsity, recall, nz, est_flops))

        if sparsity == SPARSITY_LEVELS[-1]:
            save_path = os.path.join(CHECKPOINT_DIR, "part_c_pruned.pt")
            torch.save(model.state_dict(), save_path)
            print(f"\nFinal pruned model saved: {save_path}")

    # Recommended sparsity: best FLOPs reduction within 2pp of baseline R@1
    TOLERANCE = 0.02
    candidates = [
        (sp, r, nz, fl) for sp, r, nz, fl in results
        if base_recall - r <= TOLERANCE
    ]
    if candidates:
        best = max(candidates, key=lambda x: x[0])  # highest sparsity within tolerance
        flops_reduction = 1 - best[3] / max(base_flops, 1)
        print(f"\nRecommended sparsity : {best[0]:.0%}  "
              f"(R@1={best[1]:.4f}, -{base_recall - best[1]:.4f} vs baseline, "
              f"{flops_reduction:.1%} FLOPs reduction)")


if __name__ == "__main__":
    torch.manual_seed(SEED)
    main()
