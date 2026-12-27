"""Segmentation metrics computed only on valid KITTI pixels."""

import numpy as np


def compute_metrics(y_true, y_pred, valid_mask):
    # Keep only pixels that are valid in the KITTI ground truth.
    valid = valid_mask > 0
    true_fg = (y_true == 1) & valid
    pred_fg = (y_pred == 1) & valid

    # Confusion-matrix counts.
    tp = np.sum(true_fg & pred_fg)
    fp = np.sum(~true_fg & pred_fg & valid)
    fn = np.sum(true_fg & ~pred_fg)
    tn = np.sum(~true_fg & ~pred_fg & valid)

    # Segmentation scores.
    iou = tp / (tp + fp + fn + 1e-7)
    iou_bg = tn / (tn + fp + fn + 1e-7)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    pixel_acc = (tp + tn) / (np.sum(valid) + 1e-7)

    return {
        "pixel_acc": float(pixel_acc),
        "iou": float(iou),
        "miou": float((iou + iou_bg) / 2.0),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }
