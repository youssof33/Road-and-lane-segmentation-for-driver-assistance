"""Training, validation and checkpoint utilities shared by all four scripts."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (
    DEFAULT_DATA_ROOT,
    IGNORE_INDEX,
    NUM_CLASSES,
    KITTISegmentationDataset,
    make_split,
)
from .losses import CrossEntropyDiceLoss
from .metrics import SegmentationMetrics

NEW_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_train_args(
    description,
    default_epochs,
    default_lr,
    default_encoder_lr_scale=1.0,
    add_freeze_flag=False,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--task",
        choices=("road", "lane"),
        default="road",
        help="Segmentation target: road area or lane markings.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="KITTI data_road folder (default: datasets/KITTI/data_road).",
    )
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=[256, 768],
        metavar=("H", "W"),
        help="Training resolution (height width). Use multiples of 32.",
    )
    parser.add_argument("--lr", type=float, default=default_lr, help="Decoder/head learning rate.")
    parser.add_argument(
        "--encoder-lr-scale",
        type=float,
        default=default_encoder_lr_scale,
        help="Encoder learning rate = lr * this value.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--fg-weight",
        type=float,
        default=None,
        help="Foreground class weight for cross-entropy (default: 1 road, 20 lane).",
    )
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience (0 = off).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder. Default: model/runs/<task>_<model>_<full|finetune>.",
    )
    if add_freeze_flag:
        parser.add_argument(
            "--freeze-encoder",
            action="store_true",
            help="Keep encoder weights frozen (batch-norm stays in eval mode).",
        )
    return parser


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp, freeze_encoder=False):
    model.train()
    if freeze_encoder:
        # Frozen BatchNorm must not update running statistics.
        model.encoder.eval()

    running_loss = 0.0
    seen = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item()) * images.size(0)
        seen += images.size(0)

    return running_loss / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp=False):
    model.eval()
    metrics = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    total_loss = 0.0
    seen = 0
    forward_time = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_time += time.perf_counter() - start

        with torch.amp.autocast("cuda", enabled=amp):
            loss = criterion(logits, masks)

        total_loss += float(loss.item()) * images.size(0)
        metrics.update(logits, masks)
        seen += images.size(0)

    result = metrics.compute(fps=(seen / forward_time) if forward_time > 0 else 0.0)
    result["loss"] = total_loss / max(seen, 1)
    return result


def run_training(args, model_name, pretrained, build_model):
    """Run one experiment: ``model_name`` in {fcn, unet}, ``pretrained`` bool.

    ``pretrained=False`` is the full model (random weights, from scratch).
    ``pretrained=True`` is the fine-tuned model (ImageNet-pretrained encoder).
    """
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp and device.type == "cuda")
    img_size = tuple(int(v) for v in args.img_size)
    if img_size[0] % 32 != 0 or img_size[1] % 32 != 0:
        raise ValueError("img-size height and width must be divisible by 32.")

    task = args.task
    mode = "finetune" if pretrained else "full"
    out_dir = args.out_dir or (NEW_ROOT / "runs" / f"{task}_{model_name}_{mode}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = out_dir

    freeze_encoder = bool(getattr(args, "freeze_encoder", False))
    fg_weight = args.fg_weight
    if fg_weight is None:
        fg_weight = 20.0 if task == "lane" else 1.0

    # Deterministic split, identical for all four models on the same task.
    data_root = Path(args.data_root)
    split = make_split(data_root, task, val_fraction=args.val_fraction, seed=args.seed)
    if not split["val_images"]:
        raise ValueError("Validation split is empty; use --val-fraction > 0.")
    with open(out_dir / "split.json", "w") as f:
        json.dump(
            {
                **split,
                "train_count": len(split["train_images"]),
                "val_count": len(split["val_images"]),
            },
            f,
            indent=2,
        )

    train_dataset = KITTISegmentationDataset(
        data_root, task, image_names=split["train_images"], img_size=img_size, augment=True
    )
    val_dataset = KITTISegmentationDataset(
        data_root, task, image_names=split["val_images"], img_size=img_size, augment=False
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(num_classes=NUM_CLASSES, pretrained=pretrained).to(device)
    criterion = CrossEntropyDiceLoss(
        fg_weight=fg_weight, dice_weight=args.dice_weight, ignore_index=IGNORE_INDEX
    ).to(device)

    encoder_params = list(model.encoder.parameters())
    if freeze_encoder:
        for param in encoder_params:
            param.requires_grad = False

    other_params = [
        p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad
    ]
    trainable_encoder = [p for p in encoder_params if p.requires_grad]
    param_groups = [{"params": other_params, "lr": args.lr}]
    if trainable_encoder:
        param_groups.append(
            {"params": trainable_encoder, "lr": args.lr * args.encoder_lr_scale}
        )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())

    print(f"Device: {device} | AMP: {amp}")
    print(f"Experiment: task={task} | model={model_name} | mode={mode}")
    print(f"Encoder pretrained: {pretrained} | encoder frozen: {freeze_encoder}")
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    print(f"Image size: {img_size[0]}x{img_size[1]} | fg_weight={fg_weight} | dice_weight={args.dice_weight}")
    print(f"Parameters: {trainable_count:,} trainable / {total_count:,} total")
    print(f"Output folder: {out_dir}")

    history_path = out_dir / "history.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_pixel_acc",
        "val_iou",
        "val_miou",
        "val_dice",
        "val_precision",
        "val_recall",
        "val_fps",
        "seconds",
    ]
    with open(history_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    best_iou = -1.0
    best_epoch = 0
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            amp,
            freeze_encoder=freeze_encoder,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, amp=amp)
        elapsed = time.time() - start_time

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_metrics['loss']:.6f}",
            "val_pixel_acc": f"{val_metrics['pixel_acc']:.6f}",
            "val_iou": f"{val_metrics['iou']:.6f}",
            "val_miou": f"{val_metrics['miou']:.6f}",
            "val_dice": f"{val_metrics['dice']:.6f}",
            "val_precision": f"{val_metrics['precision']:.6f}",
            "val_recall": f"{val_metrics['recall']:.6f}",
            "val_fps": f"{val_metrics['fps']:.2f}",
            "seconds": f"{elapsed:.1f}",
        }
        with open(history_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | val loss {val_metrics['loss']:.4f} | "
            f"IoU {val_metrics['iou'] * 100:.2f}% | Dice {val_metrics['dice'] * 100:.2f}% | "
            f"P {val_metrics['precision'] * 100:.2f}% | R {val_metrics['recall'] * 100:.2f}% | "
            f"mIoU {val_metrics['miou'] * 100:.2f}% | {val_metrics['fps']:.1f} FPS | {elapsed:.1f}s"
        )

        checkpoint = {
            "model_name": model_name,
            "model_state": model.state_dict(),
            "task": task,
            "pretrained": bool(pretrained),
            "encoder_frozen": freeze_encoder,
            "num_classes": NUM_CLASSES,
            "img_size": list(img_size),
            "fg_weight": float(fg_weight),
            "dice_weight": float(args.dice_weight),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "args": dict(vars(args)),
        }
        torch.save(checkpoint, out_dir / "last_model.pth")

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            torch.save(checkpoint, out_dir / "best_model.pth")
            with open(out_dir / "best_metrics.json", "w") as f:
                json.dump(
                    {
                        "epoch": epoch,
                        "task": task,
                        "model": model_name,
                        "mode": mode,
                        "pretrained": bool(pretrained),
                        **val_metrics,
                    },
                    f,
                    indent=2,
                )

        if args.patience > 0 and (epoch - best_epoch) >= args.patience:
            print(f"Early stopping: no IoU improvement for {args.patience} epochs.")
            break

    print(
        f"Done. Best val IoU {best_iou * 100:.2f}% at epoch {best_epoch}. "
        f"Checkpoint: {out_dir / 'best_model.pth'}"
    )
    return best_metrics
