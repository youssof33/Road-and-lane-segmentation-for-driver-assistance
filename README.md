# 17. Road and lane segmentation for driver assistance

This project segments the road and lane region from dashcam images. It uses the
KITTI Road dataset and TensorFlow/Keras. The road and lane outputs are trained
as two separate tasks.

Each task has two models, FCN and U-Net. Each model has two versions:

- full: trained from scratch
- fine-tune: uses a frozen ImageNet encoder with a new decoder

There are 8 models in total.

## Folders

- `model/` - training, evaluation and prediction code.
- `openCV/` - colour-based baseline.
- `datasets/` - local dataset files. See `DATASETS.md`.
- `results/` - results from the tests in `results/results.md`.
- `project/` - course documents.

## Install

Run commands from the repository root:

```bash
pip install -r model/requirements.txt
```

## Train

Road models:

```bash
python model/road/fcn/full_model.py
python model/road/fcn/finetune.py
python model/road/unet/full_model.py
python model/road/unet/finetune.py
```

Lane models:

```bash
python model/lane/fcn/full_model.py
python model/lane/fcn/finetune.py
python model/lane/unet/full_model.py
python model/lane/unet/finetune.py
```

Saved models and logs go to `results/runs/<task>_<model>_<full|finetune>/`.

## Evaluate

```bash
python model/evaluate.py --checkpoint results/runs/road_unet_finetune/best_model.keras
python model/evaluate.py --checkpoint results/runs/lane_unet_finetune/best_model.keras
```

## Predict

Single image:

```bash
python model/predict.py --checkpoint results/runs/lane_unet_finetune/best_model.keras --input image.png --output model/predictions/lane_sample
```

Folder or video:

```bash
python model/predict.py --checkpoint results/runs/road_unet_finetune/best_model.keras --input my_clip.mp4 --output model/predictions/my_clip_overlay.mp4
```
