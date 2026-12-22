"""Loss function shared by every model and experiment."""

import torch
import torch.nn as nn


class CrossEntropyDiceLoss(nn.Module):
    """Weighted cross-entropy plus soft Dice loss on the foreground class.

    Cross-entropy gives stable pixel-wise gradients. Dice directly optimises
    overlap, which is useful for lane markings because they cover only a very
    small fraction of the image. Pixels with ``ignore_index`` do not contribute
    to either term.
    """

    def __init__(self, fg_weight=1.0, dice_weight=0.5, ignore_index=255):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.dice_weight = float(dice_weight)
        weight = torch.tensor([1.0, float(fg_weight)], dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=self.ignore_index)

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        if self.dice_weight == 0.0:
            return ce

        valid = target != self.ignore_index
        if not valid.any():
            return ce

        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        target_fg = (target == 1).float()
        probs = probs * valid
        target_fg = target_fg * valid

        intersection = (probs * target_fg).sum()
        denominator = probs.sum() + target_fg.sum()
        dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
        return ce + self.dice_weight * dice_loss
