"""
Knowledge distillation into CompactSeparableCNN.

Loss design
-----------
Three complementary terms are combined:

    L = alpha * TripletLoss(student)
      + beta  * MSE(student_emb, teacher_emb)
      + gamma * RKDDistance(student_emb, teacher_emb)

alpha * TripletLoss
    Keeps the student's embedding space metric-learning compatible
    independently of the teacher.

beta * MSE(student, teacher)
    Pulls the student's embeddings towards the teacher's absolute positions.
    Fast to converge but brittle when the student and teacher have different
    capacities (the student may not fit the exact same coordinates).

gamma * RKDDistance (Park et al., CVPR 2019)
    Preserves the *relational* pairwise distance structure: items that are
    close / far in the teacher's space should be close / far in the student's.
    This is more robust than absolute alignment because it is invariant to
    rotation and scale differences between the two embedding spaces.
    The combination of MSE + RKD gives both local alignment (MSE) and global
    structural preservation (RKD).

Reference: Park, Wonpyo, et al. "Relational Knowledge Distillation."
CVPR 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/
Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html

Usage:
    python scripts/compress_distillation.py [--backbone separable_cnn]
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from config import METRIC_BATCH_SIZE, SEED
from data import get_metric_dataloader, get_retrieval_eval_dataloader
from losses import RKDDistanceLoss
from models import build_model
from train_classifier import count_flops, count_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 128
NUM_EPOCHS = 35         # extended from 30: RKD distance alignment converges slower than MSE alone
LR = 5e-4               # lowered from 1e-3: stable convergence for three-term loss; 1e-3 caused oscillation in MSE term
MARGIN = 0.3

# Loss weights (sum to 1 for interpretability)
# RKD weighted highest: it is the most informative term for a capacity-constrained student
# (invariant to embedding scale/rotation, so it transfers structure the student can actually fit)
ALPHA = 0.3    # student triplet loss    (was 0.4)
BETA  = 0.3    # MSE absolute alignment
GAMMA = 0.4    # RKD relational distance (was 0.3, raised: key differentiator vs plain MSE distillation)

CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Recall@k
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_at_k(model: nn.Module, loader, k: int = 1) -> float:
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
    topk_idx = sim.topk(k, dim=1).indices
    hits = sum(
        int((labels[topk_idx[i]] == labels[i]).any())
        for i in range(len(labels))
    )
    return hits / len(labels)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(teacher, student, loader, optimiser, rkd_fn):
    teacher.eval()
    student.train()

    triplet_fn = nn.TripletMarginLoss(margin=MARGIN, p=2)
    mse_fn     = nn.MSELoss()
    total_loss = 0.0

    for anchor, positive, negative in loader:
        anchor   = anchor.to(DEVICE)
        positive = positive.to(DEVICE)
        negative = negative.to(DEVICE)

        # Student forward
        s_ea = F.normalize(student(anchor),   dim=1)
        s_ep = F.normalize(student(positive), dim=1)
        s_en = F.normalize(student(negative), dim=1)

        # Teacher forward (no grad)
        with torch.no_grad():
            t_ea = F.normalize(teacher(anchor),   dim=1)
            t_ep = F.normalize(teacher(positive), dim=1)
            t_en = F.normalize(teacher(negative), dim=1)

        # Term 1: student's own metric loss
        triplet_loss = triplet_fn(s_ea, s_ep, s_en)

        # Term 2: MSE absolute alignment (per anchor/positive/negative)
        mse_loss = (mse_fn(s_ea, t_ea) + mse_fn(s_ep, t_ep) + mse_fn(s_en, t_en)) / 3

        # Term 3: RKD -- preserve relational distance structure
        # Stack all three roles and compare teacher/student distance matrices
        s_all = torch.cat([s_ea, s_ep, s_en], dim=0)
        t_all = torch.cat([t_ea, t_ep, t_en], dim=0)
        rkd_loss = rkd_fn(s_all, t_all)

        loss = ALPHA * triplet_loss + BETA * mse_loss + GAMMA * rkd_loss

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
    args = parser.parse_args()

    ckpt_b = os.path.join(CHECKPOINT_DIR, "part_b_retrieval.pt")
    if not os.path.exists(ckpt_b):
        raise FileNotFoundError("Run scripts/train_retrieval.py first.")

    # ---------- Teacher ----------
    teacher = build_model(args.backbone, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    teacher.load_state_dict(torch.load(ckpt_b, map_location=DEVICE))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # ---------- Student ----------
    student = build_model("compact_separable_cnn", embedding_dim=EMBEDDING_DIM).to(DEVICE)

    train_loader = get_metric_dataloader("triplet", batch_size=METRIC_BATCH_SIZE)
    eval_loader  = get_retrieval_eval_dataloader()

    rkd_fn    = RKDDistanceLoss()
    optimiser = torch.optim.Adam(student.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=NUM_EPOCHS)

    best_recall = 0.0
    ckpt_student = os.path.join(CHECKPOINT_DIR, "part_c_student.pt")

    teacher_r1 = recall_at_k(teacher, eval_loader, k=1)
    teacher_r5 = recall_at_k(teacher, eval_loader, k=5)

    # count_params filters by requires_grad — count before/after freezing
    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = count_params(student)

    loss_desc = f"alpha={ALPHA} triplet + beta={BETA} MSE + gamma={GAMMA} RKD"
    print(f"\nKnowledge distillation  ({loss_desc})")
    print(f"Teacher ({args.backbone})     R@1={teacher_r1:.4f}  R@5={teacher_r5:.4f}")
    print(f"Teacher params : {t_params:,}")
    print(f"Student params : {s_params:,}")
    print(f"\nTraining for {NUM_EPOCHS} epochs on {DEVICE}...\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        loss = train_one_epoch(teacher, student, train_loader, optimiser, rkd_fn)
        r1   = recall_at_k(student, eval_loader, k=1)
        r5   = recall_at_k(student, eval_loader, k=5)
        scheduler.step()

        if r1 > best_recall:
            best_recall = r1
            torch.save(student.state_dict(), ckpt_student)

        print(f"  Epoch {epoch:02d}/{NUM_EPOCHS}  loss={loss:.4f}  "
              f"student R@1={r1:.4f}  R@5={r5:.4f}")

    # ---------- Final summary ----------
    student.load_state_dict(torch.load(ckpt_student, map_location=DEVICE))
    final_r1 = recall_at_k(student, eval_loader, k=1)
    final_r5 = recall_at_k(student, eval_loader, k=5)

    t_flops  = count_flops(teacher)
    s_flops  = count_flops(student)
    # t_params / s_params already computed above (before teacher was frozen)

    print(f"\n{'='*60}")
    print(f"  Distillation Summary")
    print(f"{'='*60}")
    print(f"{'':28} {'Teacher':>12} {'Student':>12}")
    print(f"  {'Recall@1':<26} {teacher_r1:>12.4f} {final_r1:>12.4f}")
    print(f"  {'Recall@5':<26} {teacher_r5:>12.4f} {final_r5:>12.4f}")
    print(f"  {'Parameters':<26} {t_params:>12,} {s_params:>12,}")
    print(f"  {'FLOPs':<26} {t_flops:>12,} {s_flops:>12,}")
    print(f"\n  R@1 retained    : {final_r1 / max(teacher_r1, 1e-8):.1%}")
    print(f"  Param reduction : {1 - s_params/t_params:.1%}")
    print(f"  FLOPs reduction : {1 - s_flops/t_flops:.1%}")
    print(f"\n  Student checkpoint: {ckpt_student}")


if __name__ == "__main__":
    torch.manual_seed(SEED)
    main()
