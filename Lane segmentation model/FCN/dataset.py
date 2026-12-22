"""KITTI lane dataset for binary lane-marking segmentation.

Only the um_* images have lane ground truth (95 images). KITTI stores the
ground truth as three bit-planes:

    R channel > 0  -> valid evaluation area
    G channel      -> unused
    B channel > 0  -> lane marking

Pixels outside the valid area are ignored during training (target = 255).

Expected layout:

    <root>/
        training/
            image_2/       um_000000.png, ...
            gt_image_2/    um_lane_000000.png, ...
"""

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
NUM_CLASSES = 2  # 0 = background, 1 = lane

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def gt_path_for(image_path: Path) -> Path:
    """Map an image name to its lane ground truth: um_000000 -> um_lane_000000."""
    category, index = image_path.stem.split("_")
    return image_path.parent.parent / "gt_image_2" / f"{category}_lane_{index}.png"


class LaneDataset(Dataset):
    def __init__(self, root, split="training", img_size=(256, 768), augment=False):
        self.root = Path(root)
        self.image_dir = self.root / split / "image_2"
        self.img_size = tuple(img_size)  # (height, width)
        self.augment = augment

        # Only um_* images have lane annotations (umm_* and uu_* do not).
        self.images = sorted(p.name for p in self.image_dir.glob("um_*.png"))
        if not self.images:
            raise FileNotFoundError(
                f"No lane images found in {self.image_dir}. "
                "Check --data-root (it must point to the KITTI data_road folder)."
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.image_dir / self.images[index]
        gt_file = gt_path_for(image_path)
        if not gt_file.exists():
            raise FileNotFoundError(f"Missing ground truth for {image_path}: {gt_file}")

        image = Image.open(image_path).convert("RGB")
        gt = np.asarray(Image.open(gt_file).convert("RGB"))

        lane = (gt[:, :, 2] > 0).astype(np.uint8)   # B plane = lane
        valid = gt[:, :, 0] > 0                      # R plane = valid area
        mask = np.where(valid, lane, IGNORE_INDEX).astype(np.uint8)

        # Resize image (bilinear) and mask (nearest so labels stay intact).
        image = TF.resize(
            image, self.img_size, interpolation=TF.InterpolationMode.BILINEAR
        )
        mask = np.asarray(
            TF.resize(
                Image.fromarray(mask),
                self.img_size,
                interpolation=TF.InterpolationMode.NEAREST,
            )
        )

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
                image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))

        image = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        return image, torch.from_numpy(mask.copy()).long()
