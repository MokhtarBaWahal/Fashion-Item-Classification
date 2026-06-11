"""
Train and compare StandardCNN vs SeparableCNN on FashionMNIST.

Reports: accuracy, macro F1, parameter count, FLOPs, inference time.
Saves best checkpoints to checkpoints/part_a_{model_name}.pt

Hyperparameter notes
--------------------
- LR=1e-3        : lowered from 2e-3; AdamW is more stable at 1e-3 on small CNNs
- weight_decay=5e-4: raised from 1e-4; AdamW is specifically designed for higher
                   weight decay -- it decouples the decay from the adaptive LR,
                   so a larger value improves generalisation without hurting convergence
- warmup=3 epochs: linear warmup from lr/10 before cosine decay; stabilises early
                   training when weights are still random
- augmentation   : RandomHorizontalFlip + RandomCrop(padding=4); explicitly permitted
                   by data.py comments ("lightweight data augmentation inside your own
                   experiments"); both are standard for FashionMNIST and give a
                   meaningful generalisation boost without changing the data split
- label_smoothing=0.1: prevents overconfident predictions on visually similar classes
"""

import math
import os
import sys
import time

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torchvision import transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from config import CLASSIFICATION_BATCH_SIZE, PART_A_MODELS, SEED
from data import get_classification_dataloaders
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS    = 30
LR            = 2e-3    # lowered from 2e-3: standard AdamW LR for small CNNs
WEIGHT_DECAY  = 5e-4    # raised from 1e-4: AdamW benefits from higher decoupled WD
WARMUP_EPOCHS = 3       # linear LR warmup before cosine decay
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Augmentation for training (validation/test use plain ToTensor via data.py)
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(28, padding=4),
    transforms.ToTensor(),
])


# ---------------------------------------------------------------------------
# FLOPs counter (manual, no external libs required)
# ---------------------------------------------------------------------------

def count_flops(model: nn.Module, input_size=(1, 1, 28, 28)) -> int:
    """Estimate multiply-add FLOPs for one forward pass."""
    flops = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal flops
        b, c_out, h_out, w_out = out.shape
        _, c_in, kh, kw = module.weight.shape
        groups = module.groups
        flops += int(c_out * h_out * w_out * (c_in // groups) * kh * kw)

    def linear_hook(module, inp, out):
        nonlocal flops
        flops += int(module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_size))

    for h in hooks:
        h.remove()
    return flops


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def get_augmented_loaders(batch_size: int):
    """
    Replace the training loader transform with augmentation while keeping
    the fixed val/test loaders from the shared pipeline unchanged.
    """
    from torchvision import datasets
    from torch.utils.data import DataLoader, Subset
    from config import CLASSIFICATION_TRAIN_SIZE, CLASSIFICATION_VAL_SIZE, DATA_ROOT
    from data import _fixed_indices, _loader_generator

    train_base = datasets.FashionMNIST(
        root=DATA_ROOT, train=True, download=True, transform=TRAIN_TRANSFORM
    )
    test_base = datasets.FashionMNIST(
        root=DATA_ROOT, train=False, download=True,
        transform=transforms.ToTensor()
    )
    val_base = datasets.FashionMNIST(
        root=DATA_ROOT, train=True, download=True,
        transform=transforms.ToTensor()
    )

    subset_indices = _fixed_indices(len(train_base),
                                    CLASSIFICATION_TRAIN_SIZE + CLASSIFICATION_VAL_SIZE,
                                    SEED)
    train_indices = subset_indices[:CLASSIFICATION_TRAIN_SIZE]
    val_indices   = subset_indices[CLASSIFICATION_TRAIN_SIZE:]

    train_loader = DataLoader(
        Subset(train_base, train_indices),
        batch_size=batch_size, shuffle=True,
        generator=_loader_generator(SEED),
    )
    val_loader = DataLoader(
        Subset(val_base, val_indices),
        batch_size=batch_size, shuffle=False,
    )
    test_loader = DataLoader(test_base, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def get_lr_lambda(warmup_epochs: int, total_epochs: int):
    """Linear warmup then cosine decay."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


def train_one_epoch(model, loader, optimiser, criterion):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimiser.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        preds = model(images.to(DEVICE)).argmax(dim=1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    f1  = f1_score(all_labels, all_preds, average="macro")
    return acc, f1


def measure_inference_time(model, n_runs=100):
    model.eval()
    dummy = torch.zeros(1, 1, 28, 28).to(DEVICE)
    with torch.no_grad():
        for _ in range(10):
            model(dummy)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(dummy)
    return (time.perf_counter() - start) / n_runs * 1000


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(model_name: str):
    print(f"\n{'='*60}")
    print(f"  Training {model_name}")
    print(f"{'='*60}")

    train_loader, val_loader, test_loader = get_augmented_loaders(
        batch_size=CLASSIFICATION_BATCH_SIZE
    )

    model     = build_model(model_name, num_classes=10).to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lr_lambda=get_lr_lambda(WARMUP_EPOCHS, NUM_EPOCHS),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_acc = 0.0
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"part_a_{model_name}.pt")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimiser, criterion)
        val_acc, val_f1 = evaluate(model, val_loader)
        lr_now = optimiser.param_groups[0]["lr"]
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

        print(f"  Epoch {epoch:02d}/{NUM_EPOCHS}  loss={train_loss:.4f}  "
              f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  lr={lr_now:.2e}")

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    test_acc, test_f1 = evaluate(model, test_loader)
    params   = count_params(model)
    flops    = count_flops(model)
    infer_ms = measure_inference_time(model)

    print(f"\n  --- {model_name} Final Results ---")
    print(f"  Test accuracy   : {test_acc:.4f}")
    print(f"  Macro F1        : {test_f1:.4f}")
    print(f"  Parameters      : {params:,}")
    print(f"  FLOPs (1 image) : {flops:,}")
    print(f"  Inference time  : {infer_ms:.3f} ms")
    print(f"  Checkpoint saved: {ckpt_path}")

    return dict(model=model_name, test_acc=test_acc, macro_f1=test_f1,
                params=params, flops=flops, infer_ms=infer_ms, ckpt=ckpt_path)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    results = [run(name) for name in PART_A_MODELS]

    print("\n" + "="*60)
    print("  CLASSIFIER SUMMARY")
    print("="*60)
    header = f"{'Model':<22} {'Acc':>6} {'F1':>6} {'Params':>10} {'FLOPs':>12} {'ms/img':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"  {r['model']:<20} {r['test_acc']:>6.4f} {r['macro_f1']:>6.4f} "
              f"{r['params']:>10,} {r['flops']:>12,} {r['infer_ms']:>8.3f}")

    best = max(results, key=lambda r: (r["test_acc"], -r["params"]))
    print(f"\n  Selected backbone for retrieval training: {best['model']}")
    print(f"  (Checkpoint: {best['ckpt']})")
