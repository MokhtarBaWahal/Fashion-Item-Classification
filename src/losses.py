"""
Custom loss functions for metric learning and knowledge distillation.

BatchHardTripletLoss
    Online hard-negative mining within each mini-batch.
    For every anchor, selects the hardest positive (same class, max distance)
    and the hardest negative (different class, min distance).

    Motivation: random triplet sampling wastes most of the training signal on
    "easy" triplets that are already satisfied. Mining the hardest pairs per
    batch concentrates gradient updates where learning is still needed.
    Reference: Hermans, Beyer & Leibe (2017) "In Defense of the Triplet Loss
    for Person Re-Identification".  https://arxiv.org/abs/1703.07737
    (The same hard-mining principle underlies FaceNet, Schroff et al. 2015.)

RKDDistanceLoss
    Relational Knowledge Distillation — distance metric.
    Preserves the pairwise L2-distance structure of the teacher's embedding
    space rather than matching absolute embedding positions.

    Motivation: the student has fewer channels and may not place embeddings at
    identical coordinates as the teacher, but it CAN reproduce the *relative*
    geometry (which items are close / far apart). RKD exploits this and
    transfers retrieval structure more robustly than plain MSE alignment.
    Reference: Park et al. (2019) "Relational Knowledge Distillation".
    https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchHardTripletLoss(nn.Module):
    """
    Online batch-hard triplet loss.

    Expects a flat batch of (embedding, label) pairs where each class appears
    at least twice (use ClassBalancedSampler).  Embeddings should be
    L2-normalised before being passed in.

    Args:
        margin: soft margin for the triplet inequality (default 0.3).
        squared: if True, use squared L2 distances (slightly faster).
    """

    def __init__(self, margin: float = 0.3, squared: bool = False) -> None:
        super().__init__()
        self.margin = margin
        self.squared = squared

    def _pairwise_distances(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute N×N pairwise squared L2 distance matrix."""
        dot = embeddings @ embeddings.T                     # (N, N)
        sq_norms = dot.diagonal()                           # (N,)
        dists = sq_norms.unsqueeze(1) - 2 * dot + sq_norms.unsqueeze(0)
        dists = dists.clamp(min=0.0)
        if not self.squared:
            # Numerical stability: avoid sqrt(0)
            dists = torch.sqrt(dists + 1e-12)
        return dists

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) L2-normalised embeddings
            labels:     (N,)   integer class labels
        Returns:
            scalar loss
        """
        dists = self._pairwise_distances(embeddings)        # (N, N)
        labels = labels.view(-1, 1)                         # (N, 1)

        # Masks
        same_class = labels == labels.T                     # (N, N)  bool
        diff_class = ~same_class

        # Exclude diagonal (self-pairs) from positive mask
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        positive_mask = same_class & ~eye
        negative_mask = diff_class

        # Hardest positive: max distance among same-class pairs
        # Replace non-positive entries with 0 (they won't be selected by max)
        hard_positives = (dists * positive_mask.float()).max(dim=1).values

        # Hardest negative: min distance among different-class pairs
        # Replace non-negative entries with a large value
        INF = dists.max().detach() + 1.0
        hard_negatives = (dists + INF * (~negative_mask).float()).min(dim=1).values

        losses = F.relu(hard_positives - hard_negatives + self.margin)

        # Only average over valid anchors (those that have at least one positive)
        valid = positive_mask.any(dim=1)
        if valid.sum() == 0:
            return losses.mean()
        return losses[valid].mean()


class RKDDistanceLoss(nn.Module):
    """
    Relational Knowledge Distillation — distance term (Park et al., CVPR 2019).

    Minimises the MSE between the normalised pairwise distance matrices of the
    teacher and student embeddings.  This forces the student to reproduce the
    teacher's *relational* geometry rather than its absolute embedding positions.

    Args:
        eps: small constant for numerical stability when normalising.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def _distance_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """(N, D) → (N, N) pairwise L2 distance matrix."""
        diff = x.unsqueeze(1) - x.unsqueeze(0)             # (N, N, D)
        return diff.norm(p=2, dim=-1)                       # (N, N)

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            student: (N, D_s) student embeddings (need not be normalised)
            teacher: (N, D_t) teacher embeddings (need not be normalised)
        Returns:
            scalar RKD-D loss
        """
        s_dist = self._distance_matrix(student)             # (N, N)
        t_dist = self._distance_matrix(teacher)             # (N, N)

        # Normalise by mean distance so scale differences don't dominate
        s_dist = s_dist / (s_dist.mean() + self.eps)
        t_dist = t_dist / (t_dist.mean() + self.eps)

        return F.mse_loss(s_dist, t_dist)
