"""Save validation images as original, ground truth and prediction side by side."""

import json
from pathlib import Path

import cv2
import numpy as np

from .checkpoint import load_checkpoint
from .data import IMG_HEIGHT, IMG_WIDTH, find_pairs
from .engine import preprocess_images, resolve_threshold

TASK_COLOURS = {
    "road": (0, 200, 0),
    "lane": (255, 70, 0),
}
OVERLAY_ALPHA = 0.45


def load_rgb(path):
    """Read an image and return RGB pixels at the original resolution."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_target_mask(path):
    """Read the KITTI mask and return its binary road/lane target."""
    mask = load_rgb(path)
    return (mask[:, :, 2] > 0).astype(np.uint8)


def predict_probability(model, image_rgb, model_name, pretrained):
    """Predict a foreground probability map at the original image size."""
    resized = cv2.resize(
        image_rgb, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR
    )
    image = resized.astype(np.float32) / 255.0
    image = preprocess_images(image, model_name, pretrained)

    probabilities = model(image[None, ...], training=False).numpy()[0]
    probability = probabilities[:, :, 1]

    height, width = image_rgb.shape[:2]
    return cv2.resize(
        probability, (width, height), interpolation=cv2.INTER_LINEAR
    )


def make_overlay(image_rgb, probability, threshold, colour_rgb):
    """Colour the predicted foreground pixels on top of the original image."""
    mask = probability >= threshold
    overlay = image_rgb.copy()
    overlay[mask] = colour_rgb
    blended = image_rgb * (1.0 - OVERLAY_ALPHA) + overlay * OVERLAY_ALPHA
    return blended.astype(np.uint8)


def save_validation_comparisons(checkpoint_path, output_dir):
    """Save original, ground truth and prediction images side by side."""
    checkpoint_path = Path(checkpoint_path)
    model, config = load_checkpoint(checkpoint_path)
    task = config["task"]
    model_name = config["model_name"]
    pretrained = bool(config["pretrained"])

    with open(checkpoint_path.parent / "split.json") as f:
        val_names = set(json.load(f)["val_images"])

    pairs = [
        (image_path, mask_path)
        for image_path, mask_path in find_pairs(task)
        if image_path.name in val_names
    ]
    if not pairs:
        raise RuntimeError(f"No validation images found for {task}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = resolve_threshold(task)
    colour = TASK_COLOURS[task]

    for image_path, mask_path in pairs:
        image_rgb = load_rgb(image_path)
        target = load_target_mask(mask_path)
        gt_rgb = np.repeat((target * 255)[:, :, None], 3, axis=2)

        probability = predict_probability(
            model, image_rgb, model_name, pretrained
        )
        overlay_rgb = make_overlay(image_rgb, probability, threshold, colour)
        comparison = np.concatenate([image_rgb, gt_rgb, overlay_rgb], axis=1)

        output_path = output_dir / f"{image_path.stem}_comparison.png"
        cv2.imwrite(
            str(output_path), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
        )

    print(f"Saved {len(pairs)} comparison images to {output_dir}")
