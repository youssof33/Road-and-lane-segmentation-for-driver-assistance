"""Binary segmentation metrics accumulated over a full dataset."""

import torch


class SegmentationMetrics:
    """Accumulate a 2x2 confusion matrix for background (0) and foreground (1).

    Rows are ground truth and columns are predictions. Pixels equal to
    ``ignore_index`` are excluded, matching the KITTI valid-area rule.
    """

    def __init__(self, num_classes=2, ignore_index=255):
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.confusion = torch.zeros(self.num_classes, self.num_classes, dtype=torch.int64)

    def reset(self):
        self.confusion.zero_()

    @torch.no_grad()
    def update(self, logits, target):
        pred = logits.argmax(dim=1)
        valid = target != self.ignore_index
        if not valid.any():
            return
        indices = target[valid] * self.num_classes + pred[valid]
        counts = torch.bincount(indices.cpu(), minlength=self.num_classes * self.num_classes)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def compute(self, fps=None):
        cm = self.confusion.double()
        total = cm.sum().item()

        tn = cm[0, 0].item()
        fp = cm[0, 1].item()
        fn = cm[1, 0].item()
        tp = cm[1, 1].item()

        def safe_div(a, b):
            return a / b if b > 0 else 0.0

        iou_fg = safe_div(tp, tp + fp + fn)
        iou_bg = safe_div(tn, tn + fp + fn)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        dice = safe_div(2.0 * tp, 2.0 * tp + fp + fn)
        pixel_acc = safe_div(tp + tn, total)

        result = {
            "pixel_acc": float(pixel_acc),
            "miou": float((iou_fg + iou_bg) / 2.0),
            "iou": float(iou_fg),
            "iou_background": float(iou_bg),
            "dice": float(dice),
            "precision": float(precision),
            "recall": float(recall),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
        if fps is not None:
            result["fps"] = float(fps)
        return result
