"""Predict masks and overlays for an image, a folder of images or a video.

Examples (run from the repository root):

    python model/predict.py --checkpoint results/runs/road_fcn_finetune/best_model.keras \
        --input datasets/KITTI/data_road/testing/image_2 --output model/predictions/road

    python model/predict.py --checkpoint results/runs/lane_unet_finetune/best_model.keras \
        --input my_dashcam_clip.mp4 --output model/predictions/clip_overlay.mp4
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

NEW_ROOT = Path(__file__).resolve().parent
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from shared.checkpoint import load_checkpoint  # noqa: E402
from shared.data import IMG_HEIGHT, IMG_WIDTH  # noqa: E402
from shared.engine import preprocess_images, resolve_threshold  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Overlay colours in RGB.
TASK_COLOURS = {
    "road": (0, 200, 0),
    "lane": (255, 70, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image, folder or video.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Foreground probability threshold (default: 0.8 for lane, 0.45 for road).",
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay opacity.")
    return parser.parse_args()


def predict_probability(model, image_rgb, img_size, model_name, pretrained):
    """Return a foreground probability map resized to the original image."""
    height, width = img_size
    resized = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    image = resized.astype(np.float32) / 255.0
    image = preprocess_images(image, model_name, pretrained)

    probabilities = model(image[None, ...], training=False).numpy()[0]
    prob = probabilities[:, :, 1]

    orig_h, orig_w = image_rgb.shape[:2]
    return cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def make_overlay(image_rgb, prob, threshold, colour_rgb, alpha):
    mask = (prob >= threshold).astype(np.uint8) * 255
    mask_bool = mask > 0
    overlay = image_rgb.copy()
    overlay[mask_bool] = colour_rgb
    blended = (image_rgb * (1.0 - alpha) + overlay * alpha).astype(np.uint8)
    return blended, mask


def process_image(
    model, image_path, output_dir, task, img_size, model_name, pretrained, args
):
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prob = predict_probability(model, image_rgb, img_size, model_name, pretrained)
    overlay_rgb, mask = make_overlay(
        image_rgb, prob, args.threshold, TASK_COLOURS[task], args.alpha
    )

    overlay_path = output_dir / f"{image_path.stem}_overlay.png"
    mask_path = output_dir / f"{image_path.stem}_mask.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask)
    return overlay_path, mask_path


def process_video(
    model, video_path, output_path, task, img_size, model_name, pretrained, args
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
    )

    frames = 0
    start = time.perf_counter()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        prob = predict_probability(model, frame_rgb, img_size, model_name, pretrained)
        overlay_rgb, _ = make_overlay(
            frame_rgb, prob, args.threshold, TASK_COLOURS[task], args.alpha
        )
        writer.write(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        frames += 1
        if frames % 100 == 0:
            print(f"Processed {frames} frames...")

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - start
    print(f"Video frames: {frames} | time: {elapsed:.1f}s")


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1.")

    model, meta = load_checkpoint(args.checkpoint)
    task = meta["task"]
    model_name = meta.get("model_name")
    pretrained = bool(meta.get("pretrained", False))
    img_size = tuple(meta.get("img_size", [IMG_HEIGHT, IMG_WIDTH]))
    args.threshold = resolve_threshold(task, args.threshold)

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Task: {task} | Model: {model_name} | Pretrained: {pretrained}")
    print(f"Image size: {img_size[0]}x{img_size[1]}")
    print(f"Threshold: {args.threshold}")

    suffix = args.input.suffix.lower()
    if args.input.is_file() and suffix in VIDEO_EXTENSIONS:
        if args.output is None:
            output_path = NEW_ROOT / "predictions" / f"{args.input.stem}_overlay.mp4"
        elif args.output.suffix.lower() in VIDEO_EXTENSIONS:
            output_path = args.output
        else:
            output_path = args.output / f"{args.input.stem}_overlay.mp4"
        process_video(
            model, args.input, output_path, task, img_size, model_name, pretrained, args
        )
        print(f"Saved video: {output_path}")
        return

    output_dir = args.output or (NEW_ROOT / "predictions" / f"{task}_{model_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input.is_dir():
        image_paths = sorted(
            p
            for p in args.input.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise FileNotFoundError(f"No images found in {args.input}")
        start = time.perf_counter()
        for i, image_path in enumerate(image_paths, 1):
            relative_parent = image_path.parent.relative_to(args.input)
            out_dir = output_dir / relative_parent
            out_dir.mkdir(parents=True, exist_ok=True)
            process_image(
                model, image_path, out_dir, task, img_size, model_name, pretrained, args
            )
            if i % 50 == 0 or i == len(image_paths):
                print(f"Processed {i}/{len(image_paths)} images")
        elapsed = time.perf_counter() - start
        print(f"Images: {len(image_paths)} | time: {elapsed:.1f}s")
    else:
        overlay_path, mask_path = process_image(
            model, args.input, output_dir, task, img_size, model_name, pretrained, args
        )
        print(f"Saved overlay: {overlay_path}")
        print(f"Saved mask:    {mask_path}")


if __name__ == "__main__":
    main()
