"""U-Net fine-tuning: U-Net with an ImageNet-pretrained ResNet34 encoder.

The encoder starts from torchvision ``ResNet34_Weights.IMAGENET1K_V1``; the
U-Net decoder is new. The encoder uses a smaller learning rate than the
decoder and can optionally be frozen.

Example (run from the repository root):

    python model/unet/finetune.py --task road
    python model/unet/finetune.py --task lane
    python model/unet/finetune.py --task lane --freeze-encoder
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
        default_epochs=20,
        default_lr=3e-4,
        default_encoder_lr_scale=0.1,
        add_freeze_flag=True,
    )
    args = parser.parse_args()
    run_training(args, model_name="unet", pretrained=True, build_model=build_unet)


if __name__ == "__main__":
    main()
