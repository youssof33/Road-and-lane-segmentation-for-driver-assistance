"""Segmentation model builders used by training and inference."""

from .fcn import build_fcn8s
from .unet import build_unet

MODEL_BUILDERS = {
    "fcn": build_fcn8s,
    "unet": build_unet,
}


def build_model(name, num_classes=2, pretrained=False):
    """Build an ``fcn`` or ``unet`` model.

    ``pretrained`` only controls the initial weights (ImageNet vs random).
    Loading a checkpoint afterwards replaces every learned parameter.
    """
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}; expected one of {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](num_classes=num_classes, pretrained=pretrained)
