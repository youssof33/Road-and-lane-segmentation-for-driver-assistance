"""Save validation comparison images for the lane U-Net fine-tuned model."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
MODEL_ROOT = REPO_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from shared.visualize import save_validation_comparisons  # noqa: E402

CHECKPOINT = REPO_ROOT / "results" / "runs" / "lane_unet_finetune" / "best_model.keras"
OUTPUT_DIR = Path(__file__).resolve().parent / "images"

if __name__ == "__main__":
    save_validation_comparisons(CHECKPOINT, OUTPUT_DIR)
