# 17. Road and lane segmentation for driver assistance

Mark the drivable road and the lane markings in a dashcam video, which is the
first stage of a lane departure warning. The project follows the course path:
a colour-based baseline, then FCN, then U-Net, then a test on night and rain
footage where the baseline collapses and the networks degrade more gracefully.

## Layout

- `model/` — clean, active implementation: FCN and U-Net, full (from scratch)
  and ImageNet fine-tuned variants, for both road and lane segmentation.
  See [`model/README.md`](model/README.md) for structure and commands.
- `explain/` — the same code as `model/`, file for file, with detailed
  comments explaining every library, function and important line. Read this
  folder to understand the implementation (ignored by Git).
- `old/` — previous versions of `Road segmentation model/` and
  `Lane segmentation model/`, kept for reference only (ignored by Git).
- `openCV/` — colour-based baseline.
- `datasets/` — local data, not tracked by Git; see `DATASETS.md` for the folder
  map and label encodings.
- `notebooks/`, `results/`, `project/` — earlier notebooks, outputs and course
  documents.

## Quick start

```bash
pip install -r model/requirements.txt

# FCN and U-Net, full and fine-tuned, road and lane:
python model/fcn/full_model.py  --task road
python model/fcn/finetune.py    --task road
python model/unet/full_model.py --task road
python model/unet/finetune.py   --task road

python model/fcn/full_model.py  --task lane
python model/fcn/finetune.py    --task lane
python model/unet/full_model.py --task lane
python model/unet/finetune.py   --task lane
```

Each run writes `best_model.pth`, `last_model.pth`, `history.csv`,
`best_metrics.json` and `split.json` to `model/runs/<task>_<model>_<full|finetune>/`.

Evaluation and prediction:

```bash
python model/evaluate.py --checkpoint model/runs/road_fcn_finetune/best_model.pth
python model/predict.py --checkpoint model/runs/lane_unet_finetune/best_model.pth \
  --input my_clip.mp4 --output model/predictions/my_clip_overlay.mp4
```

See [`model/README.md`](model/README.md) for all options, outputs and training
details.
