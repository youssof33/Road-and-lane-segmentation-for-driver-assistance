"""Simplified FCN-8s training code (read-only reference version).

This file shows the same training logic as train.py, but with all GPU/CPU
handling removed:

    - no torch.device
    - no .to(device)
    - no torch.cuda checks
    - no pin_memory / non_blocking

It is meant to be read, not executed. There is deliberately no main() call at
the bottom, so running this file only defines the functions and then stops.

Use it to explain the algorithm (for the report or the demo). For real
training, use train.py, which handles the GPU automatically.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import IGNORE_INDEX, NUM_CLASSES, KITTIRoadDataset
from model import FCN8s

# Default dataset folder, relative to this file.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "KITTI" / "data_road"


def parse_args():
    """Read the training settings from the command line."""
    parser = argparse.ArgumentParser(description="Simplified FCN-8s training.")

    # Where the KITTI road data lives.
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))

    # How many passes over the training set.
    parser.add_argument("--epochs", type=int, default=25)

    # Images per training step.
    parser.add_argument("--batch-size", type=int, default=4)

    # Step size for the optimizer.
    parser.add_argument("--lr", type=float, default=3e-4)

    # Weight decay (L2 regularisation).
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    # Input resolution: height and width (must be divisible by 32).
    parser.add_argument("--img-size", type=int, nargs=2, default=[256, 768])

    # Fraction of images used for validation.
    parser.add_argument("--val-fraction", type=float, default=0.15)

    # Number of background worker processes for loading images.
    parser.add_argument("--num-workers", type=int, default=0)

    # Where to save checkpoints, history.csv and split.json.
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "runs" / "fcn8s"),
    )

    # Start from ImageNet VGG16 weights, or train from scratch.
    parser.add_argument(
        "--pretrained-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Random seed for reproducibility.
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def set_seed(seed):
    """Fix all random seeds so results are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer):
    """Train the model for one full pass over the training data."""
    # Put the model in training mode (enables BatchNorm updates and dropout).
    model.train()
    running_loss = 0.0

    for images, masks in loader:
        # 1. Clear gradients from the previous step.
        optimizer.zero_grad(set_to_none=True)

        # 2. Forward pass: get one score per class for every pixel.
        logits = model(images)

        # 3. Compute the loss against the ground-truth masks.
        loss = criterion(logits, masks)

        # 4. Backward pass: compute gradients.
        loss.backward()

        # 5. Update the weights.
        optimizer.step()

        # Add this batch's loss, scaled by batch size, for a per-image average.
        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()  # evaluation does not need gradients
def evaluate(model, loader, criterion, num_classes=NUM_CLASSES):
    """Return (average loss, pixel accuracy, mean IoU) on a dataset."""
    # Evaluation mode: BatchNorm uses running statistics, dropout is disabled.
    model.eval()
    running_loss = 0.0

    # Confusion matrix: rows = true class, columns = predicted class.
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for images, masks in loader:
        logits = model(images)
        running_loss += criterion(logits, masks).item() * images.size(0)

        # Pick the class with the highest score at each pixel.
        pred = logits.argmax(dim=1)

        # Skip pixels labelled 255 ("ignore").
        valid = masks != IGNORE_INDEX

        # Convert each (true, predicted) pair to one index, then count them.
        indices = masks[valid] * num_classes + pred[valid]
        confusion += torch.bincount(
            indices, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)

    # Standard segmentation statistics.
    tp = confusion.diag()               # true positives per class
    fp = confusion.sum(dim=0) - tp      # false positives
    fn = confusion.sum(dim=1) - tp      # false negatives

    # IoU = TP / (TP + FP + FN)
    iou = tp / (tp + fp + fn).clamp(min=1)

    # Average only over classes that actually appear in the targets.
    present = (tp + fn) > 0
    miou = iou[present].mean().item() if present.any() else 0.0

    # Pixel accuracy = correct predictions / all scored pixels.
    accuracy = tp.sum().item() / max(confusion.sum().item(), 1)

    return running_loss / len(loader.dataset), accuracy, miou


def main():
    """Full training pipeline: data -> model -> loop -> checkpoints."""
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = tuple(args.img_size)

    # One dataset with augmentation for training, one without for validation.
    base_set = KITTIRoadDataset(args.data_root, "training", img_size, augment=False)
    train_set = KITTIRoadDataset(args.data_root, "training", img_size, augment=True)

    # Split the image indices into training and validation sets.
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(base_set), generator=generator).tolist()
    val_len = max(1, int(len(base_set) * args.val_fraction))
    val_indices = indices[:val_len]
    train_indices = indices[val_len:]

    train_subset = Subset(train_set, train_indices)
    val_subset = Subset(base_set, val_indices)

    # Save the exact split so other models and the baseline use the same images.
    with open(out_dir / "split.json", "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "train_indices": train_indices,
                "val_indices": val_indices,
                "val_images": [base_set.images[i] for i in val_indices],
            },
            f,
            indent=2,
        )

    # Data loaders turn the subsets into batches.
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Build the model, loss and optimizer.
    model = FCN8s(
        num_classes=NUM_CLASSES,
        pretrained_backbone=args.pretrained_backbone,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(f"Train images: {len(train_subset)} | Val images: {len(val_subset)}")
    print(f"Image size: {img_size[0]}x{img_size[1]}")

    # Write the CSV header; one row is appended after every epoch.
    history_path = out_dir / "history.csv"
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "val_acc", "val_miou", "seconds"]
        )

    best_miou = -1.0

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        # Train for one epoch, then evaluate on the validation split.
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_miou = evaluate(model, val_loader, criterion)
        elapsed = time.time() - start

        # Print the epoch results.
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | "
            f"val acc {val_acc * 100:.2f}% | "
            f"val mIoU {val_miou * 100:.2f}% | "
            f"{elapsed:.1f}s"
        )

        # Log the same numbers for plotting later.
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                 f"{val_acc:.6f}", f"{val_miou:.6f}", f"{elapsed:.1f}"]
            )

        # Save the checkpoint after every epoch.
        checkpoint = {
            "model": model.state_dict(),
            "num_classes": NUM_CLASSES,
            "img_size": img_size,
            "args": vars(args),
        }
        torch.save(checkpoint, out_dir / "last_model.pth")

        # Keep a separate copy of the best-scoring epoch.
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(checkpoint, out_dir / "best_model.pth")

    print(f"Best val mIoU: {best_miou * 100:.2f}%")
    print(f"Checkpoint: {out_dir / 'best_model.pth'}")


# NOTE: no main() call here on purpose. This file is a reference version and is
# not meant to start training. Run train.py for the real training.
