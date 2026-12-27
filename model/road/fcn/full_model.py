"""Road FCN full model: small custom FCN-8 trained from scratch."""

import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[2]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from models.fcn import build_fcn8  # noqa: E402
from shared.engine import train_model  # noqa: E402

TASK = "road"
MODEL_NAME = "fcn"
PRETRAINED = False


def main():
    model = build_fcn8(pretrained=PRETRAINED)
    train_model(model, TASK, MODEL_NAME, PRETRAINED)


if __name__ == "__main__":
    main()
