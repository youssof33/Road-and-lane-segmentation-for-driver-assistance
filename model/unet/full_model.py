"""U-Net full model: ResNet34-encoder U-Net trained from scratch (random weights).

Example (run from the repository root):

    python model/unet/full_model.py --task road
    python model/unet/full_model.py --task lane
"""

import sys
from pathlib import Path

NEW_ROOT = Path(__file__).resolve().parents[1]
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from models.unet import build_unet  # noqa: E402
from shared.engine import parse_train_args, run_training  # noqa: E402


def main():
    parser = parse_train_args(
        description=__doc__,
        default_epochs=30,
        default_lr=1e-3,
        default_encoder_lr_scale=1.0,
        add_freeze_flag=False,
    )
    args = parser.parse_args()
    run_training(args, model_name="unet", pretrained=False, build_model=build_unet)


if __name__ == "__main__":
    main()
