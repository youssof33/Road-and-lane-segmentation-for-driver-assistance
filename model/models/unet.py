"""U-Net with a ResNet34 encoder.

The ResNet34 classification head is discarded. Its five encoder stages provide
features at strides 2, 4, 8, 16 and 32; a U-Net decoder upsamples them back to
the input resolution, concatenating the matching encoder features at each step.

Using the same architecture for both variants keeps the comparison fair:

* ``pretrained=False``: random ResNet34 encoder + random decoder (full model).
* ``pretrained=True``: ImageNet ResNet34 encoder + random decoder (fine-tuning).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """Upsample, concatenate the encoder skip, then apply ConvBlock."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        # Encoder stages: e0 (H/2, 64), e1 (H/4, 64), e2 (H/8, 128),
        # e3 (H/16, 256), e4 (H/32, 512).
        self.encoder = nn.ModuleDict(
            {
                "stem": nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu),
                "maxpool": backbone.maxpool,
                "layer1": backbone.layer1,
                "layer2": backbone.layer2,
                "layer3": backbone.layer3,
                "layer4": backbone.layer4,
            }
        )

        # Decoder: H/32 -> H/16 -> H/8 -> H/4 -> H/2 -> H.
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 64)

        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x):
        height, width = x.shape[-2:]

        # ResNet stages reduce the size by 32; pad so all skip connections align.
        pad_h = (32 - height % 32) % 32
        pad_w = (32 - width % 32) % 32
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        e0 = self.encoder["stem"](x)                  # H/2, 64
        e1 = self.encoder["layer1"](self.encoder["maxpool"](e0))  # H/4, 64
        e2 = self.encoder["layer2"](e1)               # H/8, 128
        e3 = self.encoder["layer3"](e2)               # H/16, 256
        e4 = self.encoder["layer4"](e3)               # H/32, 512

        d3 = self.up4(e4, e3)
        d2 = self.up3(d3, e2)
        d1 = self.up2(d2, e1)
        d0 = self.up1(d1, e0)

        out = self.final_conv(self.final_up(d0))
        return out[..., :height, :width]


def build_unet(num_classes=2, pretrained=False):
    return ResNetUNet(num_classes=num_classes, pretrained=pretrained)
