"""KITTI Road / Lane dataset, deterministic split and data loaders.

KITTI ground-truth images store three independent bit-planes:

    R > 0  -> valid evaluation area (pixels outside are ignored)
    B > 0  -> target class (road, or lane marking for ``um_lane`` masks)
    G      -> unused

The same code handles both tasks:

* ``road``: all 289 labelled KITTI Road images (``*_road_*.png``).
* ``lane``: the 95 ``um`` images that have lane masks (``um_lane_*.png``).

Every training script calls ``make_split`` with the same defaults, so all four
models (FCN/U-Net, full/fine-tuned) are evaluated on the exact same images.
"""

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
NUM_CLASSES = 2  # 0 = background, 1 = road or lane

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "datasets" / "KITTI" / "data_road"


def list_kitti_samples(data_root, task):
    """Return sorted ``(image_path, gt_path)`` pairs for ``road`` or ``lane``."""
    if task not in {"road", "lane"}:
        raise ValueError(f"task must be 'road' or 'lane', got {task!r}")

    data_root = Path(data_root)
    image_dir = data_root / "training" / "image_2"
    gt_dir = data_root / "training" / "gt_image_2"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"KITTI image folder not found: {image_dir}")
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"KITTI ground-truth folder not found: {gt_dir}")

    samples = []
    for image_path in sorted(image_dir.glob("*.png")):
        parts = image_path.stem.split("_")
        if len(parts) != 2:
            continue
        category, index = parts
        gt_path = gt_dir / f"{category}_{task}_{index}.png"
        if gt_path.exists():
            samples.append((image_path, gt_path))

    if not samples:
        raise FileNotFoundError(
            f"No KITTI {task} samples found in {data_root}. "
            "Expected training/image_2/*.png and matching training/gt_image_2/*.png."
        )
    return samples


def make_split(data_root, task, val_fraction=0.15, seed=42):
    """Create a deterministic, category-stratified train/validation split.

    KITTI Road has three categories (um, umm, uu). Splitting within each
    category keeps the same category balance in train and validation.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")

    names = [image_path.name for image_path, _ in list_kitti_samples(data_root, task)]
    groups = {}
    for name in names:
        category = name.split("_")[0]
        groups.setdefault(category, []).append(name)

    rng = random.Random(seed)
    train_images, val_images = [], []
    for category in sorted(groups):
        group = sorted(groups[category])
        rng.shuffle(group)
        if val_fraction == 0.0 or len(group) < 2:
            n_val = 0
        else:
            n_val = int(round(len(group) * val_fraction))
            n_val = max(1, min(len(group) - 1, n_val))
        val_images.extend(group[:n_val])
        train_images.extend(group[n_val:])

    return {
        "task": task,
        "val_fraction": val_fraction,
        "seed": seed,
        "train_images": sorted(train_images),
        "val_images": sorted(val_images),
    }


class KITTISegmentationDataset(Dataset):
    """Binary segmentation dataset for KITTI Road or KITTI Lane."""

    def __init__(
        self,
        data_root,
        task,
        image_names=None,
        img_size=(256, 768),
        augment=False,
    ):
        self.data_root = Path(data_root)
        self.task = task
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.augment = augment

        samples = list_kitti_samples(self.data_root, task)
        if image_names is not None:
            wanted = set(image_names)
            samples = [(img, gt) for img, gt in samples if img.name in wanted]
            found = {img.name for img, _ in samples}
            missing = wanted - found
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} requested images were not found for task {task!r}. "
                    f"First missing: {sorted(missing)[0]}"
                )

        self.samples = samples
        if not self.samples:
            raise ValueError("Dataset is empty")
        self.images = [img.name for img, _ in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, gt_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        gt = np.asarray(Image.open(gt_path).convert("RGB"))

        target = gt[:, :, 2] > 0       # B plane: road or lane
        valid = gt[:, :, 0] > 0        # R plane: valid evaluation area
        mask = np.where(valid, target.astype(np.uint8), IGNORE_INDEX).astype(np.uint8)

        # Resize image bilinearly and mask with nearest-neighbour to keep labels.
        height, width = self.img_size
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        mask = np.asarray(
            Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

        if self.augment:
            # Horizontal flip is valid for road/lane layout and camera geometry.
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = np.fliplr(mask).copy()

            # Mild photometric augmentation helps with shadows and weather.
            if random.random() < 0.7:
                image = TF.adjust_brightness(image, random.uniform(0.75, 1.25))
            if random.random() < 0.7:
                image = TF.adjust_contrast(image, random.uniform(0.75, 1.25))
            if random.random() < 0.5:
                image = TF.adjust_saturation(image, random.uniform(0.8, 1.2))

        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = torch.from_numpy(mask.copy()).long()
        return image_tensor, mask_tensor
