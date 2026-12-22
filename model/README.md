# Model implementation (clean)

This folder is the fresh, self-contained version of the project. It trains and
evaluates **FCN** and **U-Net** for both **road** and **lane** segmentation, in
two variants each:

| Variant | Weights at start | What is trained |
| --- | --- | --- |
| **Full model** | Random (from scratch) | Every parameter |
| **Fine-tune** | ImageNet-pretrained encoder | Encoder + new decoder/heads (full model training, not a saved checkpoint) |

The same architecture is used for the full and fine-tuned variant, so the only
difference is pretraining. This makes the comparison fair.

## Models

- **FCN-8s** (`models/fcn.py`): VGG16 encoder, 1x1 score layers on pool3/pool4/pool5,
  skip connections and learned upsampling back to the input size.
  - Full: `vgg16(weights=None)`.
  - Fine-tune: `vgg16(weights=VGG16_Weights.IMAGENET1K_V1)`.
- **U-Net** (`models/unet.py`): ResNet34 encoder + U-Net decoder with skip
  connections. The encoder has stages at 1/2, 1/4, 1/8, 1/16 and 1/32; the
  decoder concatenates matching encoder features at every step.
  - Full: `resnet34(weights=None)`.
  - Fine-tune: `resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)`.

Pretrained weights are downloaded automatically by `torchvision` on the first
fine-tuning run and cached in `~/.cache/torch/hub/checkpoints` (about 530 MB for
VGG16 and 87 MB for ResNet34).

## Tasks and dataset

- `road`: all 289 labelled KITTI Road images.
- `lane`: the 95 KITTI `um_lane` images.
- Default data path: `datasets/KITTI/data_road` (from the repository root).
- Ground truth: `R > 0` is the valid evaluation area (other pixels are ignored),
  `B > 0` is the road/lane target.
- Splits are deterministic and category-stratified. With the defaults
  (`seed=42`, `val_fraction=0.15`): road = 246 train / 43 val, lane = 81 train
  / 14 val. All models on the same task use the identical split.
- KITTI: https://www.cvlibs.net/datasets/kitti/eval_road.php

## Folder layout

```
model/
├── fcn/
│   ├── full_model.py      # FCN from scratch
│   └── finetune.py        # FCN with ImageNet VGG16 encoder
├── unet/
│   ├── full_model.py      # U-Net from scratch
│   └── finetune.py        # U-Net with ImageNet ResNet34 encoder
├── models/
│   ├── fcn.py
│   └── unet.py
├── shared/
│   ├── data.py            # KITTI road/lane dataset, augmentation, split
│   ├── losses.py          # weighted cross-entropy + soft Dice
│   ├── metrics.py         # IoU, mIoU, Dice, precision, recall, pixel accuracy
│   ├── engine.py          # training/validation loop
│   └── checkpoint.py      # checkpoint loading
├── evaluate.py            # compute the full metric set for a checkpoint
├── predict.py             # images / folders / videos -> masks + overlays
├── requirements.txt
└── runs/                  # generated, ignored by Git
```

## Install

```bash
pip install -r model/requirements.txt
```

Run all commands below from the repository root. Use `python3` if `python` is
not available on your machine.

## Train the four models

### Road

```bash
python model/fcn/full_model.py      --task road
python model/fcn/finetune.py        --task road
python model/unet/full_model.py     --task road
python model/unet/finetune.py       --task road
```

### Lane

```bash
python model/fcn/full_model.py      --task lane
python model/fcn/finetune.py        --task lane
python model/unet/full_model.py     --task lane
python model/unet/finetune.py       --task lane
```

Optional flags for the fine-tuning scripts:

```bash
--freeze-encoder        # keep the pretrained encoder frozen
--encoder-lr-scale 0.1  # encoder LR = lr * 0.1 (default)
```

Common flags: `--epochs`, `--batch-size`, `--img-size 256 768`, `--lr`,
`--val-fraction`, `--fg-weight`, `--dice-weight`, `--patience`, `--num-workers`,
`--no-amp`, `--seed`, `--data-root`, `--out-dir`. Run any script with `--help`
for the complete list.

## Outputs

Every experiment writes to its own folder, for example:

```
model/runs/road_fcn_full/
model/runs/road_fcn_finetune/
model/runs/lane_unet_full/
model/runs/lane_unet_finetune/
```

Inside each folder:

- `best_model.pth` - best validation foreground IoU
- `last_model.pth` - last epoch
- `history.csv` - one row per epoch: loss, pixel accuracy, IoU, mIoU, Dice,
  precision, recall, FPS and seconds
- `best_metrics.json` - metrics at the best epoch
- `split.json` - exact train/validation image names

Checkpoints store the model name, task, pretrained flag, image size, loss
settings and the original arguments, so evaluation and prediction can rebuild
the network automatically.

## Evaluate

```bash
python model/evaluate.py --checkpoint model/runs/road_fcn_finetune/best_model.pth
python model/evaluate.py --checkpoint model/runs/lane_unet_finetune/best_model.pth --split val
```

`--split` can be `val` (default), `train` or `all`. Metrics are computed only
on valid KITTI pixels (`R > 0` in the ground-truth mask). `iou` is foreground
IoU, `miou` is the mean of background and foreground IoU.

## Predict images or video

```bash
# Single image -> <output>/<name>_mask.png and <name>_overlay.png
python model/predict.py \
  --checkpoint model/runs/lane_unet_finetune/best_model.pth \
  --input datasets/KITTI/data_road/testing/image_2/um_000000.png \
  --output model/predictions/lane_sample

# Folder of images
python model/predict.py \
  --checkpoint model/runs/road_fcn_finetune/best_model.pth \
  --input datasets/KITTI/data_road/testing/image_2 \
  --output model/predictions/road_test

# Video -> annotated .mp4 (audio is not copied)
python model/predict.py \
  --checkpoint model/runs/lane_unet_finetune/best_model.pth \
  --input my_dashcam_clip.mp4 \
  --output model/predictions/my_dashcam_clip_overlay.mp4
```

Overlay colours: green for road, orange-red for lane markings.

## Training details

- Loss: weighted cross-entropy + soft Dice (`fg_weight`: 1 for road, 20 for
  lane; `dice_weight`: 0.5).
- Optimizer: AdamW, weight decay `1e-4`, mixed precision (AMP) on CUDA.
- Model selection: best validation foreground IoU; early stopping patience 8.
- Defaults:
  - FCN full: 30 epochs, LR `3e-4`.
  - FCN fine-tune: 20 epochs, LR `1e-4`, encoder LR scale `0.1`.
  - U-Net full: 30 epochs, LR `1e-3`.
  - U-Net fine-tune: 20 epochs, LR `3e-4`, encoder LR scale `0.1`.
- ImageNet normalization is used, with random horizontal flip and mild
  brightness/contrast/saturation augmentation during training.

Note: KITTI has only 289 road and 95 lane training images. From-scratch models
are expected to overfit more than the pretrained fine-tuned models. Use
`--epochs`, augmentation and early stopping as needed, and report which images
were used for validation.
