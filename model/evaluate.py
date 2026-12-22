"""Evaluate a trained checkpoint with the full set of segmentation metrics.

Example (run from the repository root):

    python model/evaluate.py --checkpoint model/runs/road_fcn_full/best_model.pth
    python model/evaluate.py --checkpoint model/runs/lane_unet_finetune/best_model.pth --split val
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

NEW_ROOT = Path(__file__).resolve().parent
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from shared.checkpoint import load_checkpoint  # noqa: E402
from shared.data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    IGNORE_INDEX,
    KITTISegmentationDataset,
    list_kitti_samples,
    make_split,
)
from shared.engine import evaluate  # noqa: E402
from shared.losses import CrossEntropyDiceLoss  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "train", "all"), default="val")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp and device.type == "cuda")

    model, ckpt = load_checkpoint(args.checkpoint, device)
    task = ckpt["task"]
    ckpt_args = ckpt.get("args", {})
    data_root = Path(args.data_root or ckpt_args.get("data_root") or DEFAULT_DATA_ROOT)
    img_size = tuple(ckpt.get("img_size", [256, 768]))

    split_path = Path(args.checkpoint).parent / "split.json"
    if split_path.exists():
        with open(split_path) as f:
            split = json.load(f)
    else:
        split = make_split(
            data_root,
            task,
            val_fraction=float(ckpt_args.get("val_fraction", 0.15)),
            seed=int(ckpt_args.get("seed", 42)),
        )

    if args.split == "val":
        names = split["val_images"]
    elif args.split == "train":
        names = split["train_images"]
    else:
        names = [p.name for p, _ in list_kitti_samples(data_root, task)]

    dataset = KITTISegmentationDataset(
        data_root, task, image_names=names, img_size=img_size, augment=False
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    fg_weight = float(ckpt.get("fg_weight", 20.0 if task == "lane" else 1.0))
    criterion = CrossEntropyDiceLoss(
        fg_weight=fg_weight,
        dice_weight=float(ckpt.get("dice_weight", 0.5)),
        ignore_index=IGNORE_INDEX,
    ).to(device)

    metrics = evaluate(model, loader, criterion, device, amp=amp)
    result = {
        "checkpoint": str(args.checkpoint),
        "task": task,
        "model": ckpt.get("model_name"),
        "pretrained": bool(ckpt.get("pretrained", False)),
        "split": args.split,
        "num_images": len(dataset),
        "metrics": metrics,
    }

    out_path = args.out or (Path(args.checkpoint).parent / f"eval_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
