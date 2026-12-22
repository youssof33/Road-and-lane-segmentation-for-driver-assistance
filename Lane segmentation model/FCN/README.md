# FCN-8s — KITTI Lane Segmentation

Fully Convolutional Network (FCN-8s) with a VGG16 encoder for binary
lane-marking segmentation on the KITTI `um_lane` masks.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | FCN-8s architecture |
| `dataset.py` | KITTI lane loader (image + lane mask) |
| `train.py` | Training / validation loop with class weighting |
| `predict.py` | Inference and mask overlay |
| `requirements.txt` | Python dependencies |

## Dataset

Uses the same KITTI `data_road` layout, but only the **95 `um_*` images** have
lane ground truth:

```
data_road/
  training/
    image_2/       # um_000000.png, ...
    gt_image_2/    # um_lane_000000.png, ...
```

KITTI ground truth is stored as bit-planes: the **R** channel marks the valid
evaluation area, the **B** channel marks the lane marking. Pixels outside the
valid area are ignored by the loss.

Lane pixels are a tiny fraction of each image, so `train.py` uses a weighted
cross-entropy (`--lane-weight`, default 20 for the lane class).

## Train

### In VS Code (recommended)

Open the **Run and Debug** panel (`Ctrl+Shift+D`), choose **Train FCN (lane)**,
then press `F5` or `Ctrl+F5`.

### From a terminal

Run from this folder:

```bash
python train.py --epochs 25 --batch-size 4 --lr 3e-4
```

Useful options:

- `--pretrained-backbone` / `--no-pretrained-backbone` — ImageNet VGG16 is used
  by default.
- `--lane-weight 20` — loss weight for lane pixels.
- `--val-fraction 0.2` — fraction of the 95 images used for validation.
- `--out-dir runs/fcn8s` — where `best_model.pth`, `last_model.pth`,
  `history.csv` and `split.json` are saved.

## Predict

```bash
python predict.py
```

With no arguments it uses `runs/fcn8s/best_model.pth` and the KITTI testing
images. For every image it writes `<name>_mask.png` and `<name>_overlay.png`
(green = lane).
