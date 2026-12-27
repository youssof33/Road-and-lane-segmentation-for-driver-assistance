"""Load KITTI road/lane images and masks only."""

from pathlib import Path

import cv2
import numpy as np

IMG_HEIGHT = 256
IMG_WIDTH = 768
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / "KITTI" / "data_road"


def find_pairs(task):
    """Find matching image and mask paths for road or lane."""
    image_dir = DATA_DIR / "training" / "image_2"
    mask_dir = DATA_DIR / "training" / "gt_image_2"

    pairs = []
    for image_path in sorted(image_dir.glob("*.png")):
        category, index = image_path.stem.split("_")
        mask_path = mask_dir / f"{category}_{task}_{index}.png"
        if mask_path.exists():
            pairs.append((image_path, mask_path))
    return pairs


def load_image(image_path):
    """Read one image, convert to RGB, resize and scale to [0, 1]."""
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    return image.astype(np.float32) / 255.0


def load_mask(mask_path):
    """Read one KITTI mask: R = valid area, B = road/lane target."""
    mask = cv2.cvtColor(cv2.imread(str(mask_path)), cv2.COLOR_BGR2RGB)
    valid = (mask[:, :, 0] > 0).astype(np.float32)
    target = (mask[:, :, 2] > 0).astype(np.uint8)

    target = cv2.resize(
        target, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST
    )
    valid = cv2.resize(
        valid, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST
    )
    return target, valid


def load_data(task):
    """Load all images, masks and valid masks for one task."""
    X, Y, W, names = [], [], [], []

    for image_path, mask_path in find_pairs(task):
        target_mask, valid_mask = load_mask(mask_path)
        X.append(load_image(image_path))
        Y.append(target_mask)
        W.append(valid_mask)
        names.append(image_path.name)

    return (
        np.array(X, dtype=np.float32),
        np.array(Y, dtype=np.uint8),
        np.array(W, dtype=np.float32),
        names,
    )
