"""Road U-Net fine-tuning: U-Net decoder on a frozen ImageNet MobileNetV2 encoder."""

import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[2]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from models.unet import build_unet  # noqa: E402
from shared.engine import train_model  # noqa: E402

TASK = "road"
MODEL_NAME = "unet"
PRETRAINED = True


def main():
    model = build_unet(pretrained=PRETRAINED)
    train_model(model, TASK, MODEL_NAME, PRETRAINED)


if __name__ == "__main__":
    main()
