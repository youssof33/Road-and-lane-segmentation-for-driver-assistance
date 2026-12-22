"""FCN fine-tuning: FCN-8s with an ImageNet-pretrained VGG16 encoder.

The encoder starts from torchvision ``VGG16_Weights.IMAGENET1K_V1``; the FCN
heads are new. The encoder uses a smaller learning rate than the heads and can
optionally be frozen.

Example (run from the repository root):

    python model/fcn/finetune.py --task road
    python model/fcn/finetune.py --task lane
    python model/fcn/finetune.py --task lane --freeze-encoder
"""

import sys
from pathlib import Path

NEW_ROOT = Path(__file__).resolve().parents[1]
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from models.fcn import build_fcn8s  # noqa: E402
from shared.engine import parse_train_args, run_training  # noqa: E402


def main():
    parser = parse_train_args(
        description=__doc__,
        default_epochs=20,
        default_lr=1e-4,
        default_encoder_lr_scale=0.1,
        add_freeze_flag=True,
    )
    args = parser.parse_args()
    run_training(args, model_name="fcn", pretrained=True, build_model=build_fcn8s)


if __name__ == "__main__":
    main()
