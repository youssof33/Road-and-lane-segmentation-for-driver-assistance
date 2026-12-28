# Model implementation (TensorFlow / Keras)

This folder has two independent task folders, `road/` and `lane/`. Each task
has FCN and U-Net, each in a full (from-scratch) version and a fine-tuned
(ImageNet) version:

| Folder | Model | Variant | Weights at start | What is trained |
| --- | --- | --- | --- | --- |
| `road/` or `lane/` | FCN | full | Random (from scratch) | Every parameter |
| `road/` or `lane/` | FCN | fine-tune | ImageNet VGG16 encoder | Frozen encoder + new decoder |
| `road/` or `lane/` | U-Net | full | Random (from scratch) | Every parameter |
| `road/` or `lane/` | U-Net | fine-tune | ImageNet MobileNetV2 encoder | Frozen encoder + new decoder |

## Models

- **FCN** (`models/fcn.py`)
  - Full: small custom FCN-8 built from scratch.
  - Fine-tune: FCN decoder on a frozen ImageNet `VGG16` encoder.
- **U-Net** (`models/unet.py`)
  - Full: small custom U-Net built from scratch.
  - Fine-tune: U-Net decoder on a frozen ImageNet `MobileNetV2` encoder.

Pretrained weights are downloaded automatically by Keras on the first
fine-tuning run and cached in `~/.keras/models`.

## Dataset

- `road`: all 289 labelled KITTI Road images.
- `lane`: the 95 KITTI `um_lane` images.
- Data path: `datasets/KITTI/data_road`.
- Ground truth: `R > 0` is the valid evaluation area, `B > 0` is the target.
- Input size: `256 x 768`.
- Split: 80/20 train/validation (`train_test_split`, `random_state=42`).
  - road: 231 train / 58 validation
  - lane: 76 train / 19 validation
- No data augmentation.

## Folder layout

```
model/
├── road/
│   ├── fcn/
│   │   ├── full_model.py      # road FCN from scratch
│   │   └── finetune.py        # road FCN with frozen ImageNet VGG16
│   └── unet/
│       ├── full_model.py      # road U-Net from scratch
│       └── finetune.py        # road U-Net with frozen ImageNet MobileNetV2
├── lane/
│   ├── fcn/
│   │   ├── full_model.py      # lane FCN from scratch
│   │   └── finetune.py        # lane FCN with frozen ImageNet VGG16
│   └── unet/
│       ├── full_model.py      # lane U-Net from scratch
│       └── finetune.py        # lane U-Net with frozen ImageNet MobileNetV2
├── models/
│   ├── fcn.py
│   └── unet.py
├── shared/
│   ├── data.py            # load KITTI images/masks, preprocessing
│   ├── metrics.py         # IoU, mIoU, Dice, precision, recall, pixel accuracy
│   ├── engine.py          # training settings + train_model
│   └── checkpoint.py      # load saved model + config
├── evaluate.py            # evaluate a checkpoint
├── predict.py             # predict images / folders / videos
├── requirements.txt
└── runs/                  # generated, ignored by Git
```

## Install

```bash
pip install -r model/requirements.txt
```

Run commands from the repository root. Use `python3` if `python` is not
available.

## Train

### Road

```bash
python model/road/fcn/full_model.py
python model/road/fcn/finetune.py
python model/road/unet/full_model.py
python model/road/unet/finetune.py
```

### Lane

```bash
python model/lane/fcn/full_model.py
python model/lane/fcn/finetune.py
python model/lane/unet/full_model.py
python model/lane/unet/finetune.py
```

Training settings live at the top of `shared/engine.py`:

- epochs: 100 for all models
- batch size: 4
- optimizer: Adam, learning rate `2e-4`
- loss: sparse categorical cross-entropy with valid-mask sample weights
  (lane foreground weight: 5)
- prediction threshold: `0.8` for lane, `0.45` for road
- validation metrics: IoU and Dice are computed every epoch on the validation
  split using the task threshold
- model selection: best checkpoint saved by validation Dice
- early stopping: patience 8 on validation Dice
- `ReduceLROnPlateau`: factor 0.5, patience 3 on `val_loss`

## Outputs

Each run writes to `model/runs/<task>_<model>_<full|finetune>/`:

- `best_model.keras`
- `last_model.keras`
- `history.csv` - loss, accuracy, validation loss, validation IoU and validation Dice per epoch
- `best_metrics.json` - final validation metrics
- `split.json` - train/validation image names
- `run_config.json` - task, model and image size for evaluation/prediction

## Evaluate

```bash
python model/evaluate.py --checkpoint model/runs/road_fcn_finetune/best_model.keras
python model/evaluate.py --checkpoint model/runs/lane_unet_finetune/best_model.keras --split val
```

`--split` can be `val` (default), `train` or `all`. Reported metrics are pixel
accuracy, IoU, mIoU, Dice, precision and recall on valid KITTI pixels.

## Validation comparison images

Each model folder under `model/runs/<task>/<model>/<mode>/` contains a
`predict_images.py` script. Running it saves validation images as
`images/<image>_comparison.png`, with the original image, ground-truth mask and
predicted overlay placed side by side.

## Predict

```bash
# Single image
python model/predict.py \
  --checkpoint model/runs/lane_unet_finetune/best_model.keras \
  --input datasets/KITTI/data_road/testing/image_2/um_000000.png \
  --output model/predictions/lane_sample

# Folder
python model/predict.py \
  --checkpoint model/runs/road_fcn_finetune/best_model.keras \
  --input datasets/KITTI/data_road/testing/image_2 \
  --output model/predictions/road_test

# Video
python model/predict.py \
  --checkpoint model/runs/lane_unet_finetune/best_model.keras \
  --input my_dashcam_clip.mp4 \
  --output model/predictions/my_dashcam_clip_overlay.mp4
```
