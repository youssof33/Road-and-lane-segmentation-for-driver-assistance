"""Load a trained checkpoint for evaluation or prediction."""

from pathlib import Path

import torch

from models import build_model


def load_checkpoint(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        ckpt["model_name"],
        num_classes=int(ckpt.get("num_classes", 2)),
        pretrained=False,  # only architecture matters; state_dict replaces weights
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
