# Results

## Test 1
Baseline: 30 epochs, lane weight 20, lane threshold 0.5, road threshold 0.5, no augmentation.

| Model | Pixel Acc | IoU | mIoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Road FCN full | 97.24% | 86.13% | 91.40% | 92.55% | 92.92% | 92.19% |
| Road FCN fine-tune | 93.83% | 70.56% | 81.66% | 82.74% | 86.36% | 79.42% |
| Road U-Net full | 97.27% | 85.98% | 91.35% | 92.46% | 95.00% | 90.05% |
| Road U-Net fine-tune | 98.53% | 92.39% | 95.30% | 96.05% | 96.50% | 95.59% |
| Lane FCN full | 91.95% | 50.23% | 70.73% | 66.87% | 50.33% | 99.62% |
| Lane FCN fine-tune | 86.75% | 35.45% | 60.58% | 52.34% | 37.03% | 89.20% |
| Lane U-Net full | 96.46% | 69.52% | 82.83% | 82.02% | 70.09% | 98.84% |
| Lane U-Net fine-tune | 98.19% | 81.78% | 89.91% | 89.98% | 82.18% | 99.41% |

## Test 2
Lane only: weight 10, lane threshold 0.6, 30 epochs.

| Model | Pixel Acc | IoU | mIoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Road FCN full | - | - | - | - | - | - |
| Road FCN fine-tune | - | - | - | - | - | - |
| Road U-Net full | - | - | - | - | - | - |
| Road U-Net fine-tune | - | - | - | - | - | - |
| Lane FCN full | 95.57% | 64.21% | 79.70% | 78.21% | 65.27% | 97.55% |
| Lane FCN fine-tune | 87.93% | 36.89% | 61.95% | 53.90% | 39.15% | 86.46% |
| Lane U-Net full | 97.56% | 76.61% | 86.98% | 86.76% | 77.82% | 98.01% |
| Lane U-Net fine-tune | 98.81% | 87.17% | 92.94% | 93.14% | 87.84% | 99.13% |

## Test 3
Lane only: weight 10, lane threshold 0.7, 50 epochs.

| Model | Pixel Acc | IoU | mIoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Road FCN full | - | - | - | - | - | - |
| Road FCN fine-tune | - | - | - | - | - | - |
| Road U-Net full | - | - | - | - | - | - |
| Road U-Net fine-tune | - | - | - | - | - | - |
| Lane FCN full | 97.01% | 72.81% | 84.78% | 84.27% | 73.91% | 98.00% |
| Lane FCN fine-tune | 92.46% | 49.63% | 70.74% | 66.33% | 52.15% | 91.12% |
| Lane U-Net full | 98.26% | 82.09% | 90.10% | 90.17% | 83.56% | 97.91% |
| Lane U-Net fine-tune | 98.94% | 88.36% | 93.60% | 93.82% | 89.29% | 98.83% |

## Test 4
All models: weight 5, lane threshold 0.8, road threshold 0.45, lane FCN fine-tune 80 epochs, others 50 epochs.

| Model | Pixel Acc | IoU | mIoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Road FCN full | 97.24% | 86.29% | 91.48% | 92.64% | 91.93% | 93.36% |
| Road FCN fine-tune | 95.03% | 75.84% | 84.97% | 86.26% | 88.86% | 83.80% |
| Road U-Net full | 97.53% | 87.42% | 92.22% | 93.29% | 94.30% | 92.29% |
| Road U-Net fine-tune | 97.99% | 89.83% | 93.70% | 94.64% | 93.94% | 95.36% |
| Lane FCN full | 98.54% | 84.20% | 91.31% | 91.42% | 87.71% | 95.46% |
| Lane FCN fine-tune | 95.11% | 59.50% | 77.11% | 74.61% | 64.71% | 88.07% |
| Lane U-Net full | 98.58% | 83.56% | 91.02% | 91.04% | 94.14% | 88.14% |
| Lane U-Net fine-tune | 99.22% | 91.05% | 95.10% | 95.32% | 92.94% | 97.82% |

## Combined (IoU)

| Model | Test 1 | Test 2 | Test 3 | Test 4 |
|---|---:|---:|---:|---:|
| Road FCN full | 86.13% | - | - | 86.29% |
| Road FCN fine-tune | 70.56% | - | - | 75.84% |
| Road U-Net full | 85.98% | - | - | 87.42% |
| Road U-Net fine-tune | 92.39% | - | - | 89.83% |
| Lane FCN full | 50.23% | 64.21% | 72.81% | 84.20% |
| Lane FCN fine-tune | 35.45% | 36.89% | 49.63% | 59.50% |
| Lane U-Net full | 69.52% | 76.61% | 82.09% | 83.56% |
| Lane U-Net fine-tune | 81.78% | 87.17% | 88.36% | 91.05% |
