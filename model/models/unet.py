"""U-Net builders in TensorFlow/Keras.

Two variants are provided:

* ``pretrained=False``: small custom U-Net trained from scratch (full model).
* ``pretrained=True``: U-Net with a frozen ImageNet-pretrained MobileNetV2
  encoder and a new decoder with skip connections.
"""

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2


def _conv_block(x, filters):
    """Two 3x3 convolution + ReLU layers."""
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def build_full_unet(num_classes=2, input_shape=(256, 768, 3)):
    """Small custom U-Net trained from scratch."""
    # Encoder: four convolution + pooling stages.
    inputs = layers.Input(shape=input_shape)

    c1 = _conv_block(inputs, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = _conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    c3 = _conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)

    c4 = _conv_block(p3, 128)
    p4 = layers.MaxPooling2D()(c4)

    # Bottleneck at the lowest resolution.
    bottleneck = _conv_block(p4, 256)

    # Decoder: upsample and concatenate the matching encoder feature map.
    u4 = layers.UpSampling2D(size=(2, 2))(bottleneck)
    u4 = layers.Concatenate()([u4, c4])
    c5 = _conv_block(u4, 128)

    u3 = layers.UpSampling2D(size=(2, 2))(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = _conv_block(u3, 64)

    u2 = layers.UpSampling2D(size=(2, 2))(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = _conv_block(u2, 32)

    u1 = layers.UpSampling2D(size=(2, 2))(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = _conv_block(u1, 16)

    output = layers.Conv2D(
        num_classes, 1, padding="same", activation="softmax"
    )(c8)

    return Model(inputs, output, name="unet_custom_from_scratch")


def build_pretrained_unet(num_classes=2, input_shape=(256, 768, 3)):
    """U-Net with a frozen ImageNet-pretrained MobileNetV2 encoder."""
    # Frozen MobileNetV2 encoder loaded with ImageNet weights.
    encoder = MobileNetV2(include_top=False, weights="imagenet", input_shape=input_shape)
    encoder.trainable = False

    # Features from four encoder stages used as skip connections.
    skip_names = [
        "block_1_expand_relu",
        "block_3_expand_relu",
        "block_6_expand_relu",
        "block_13_expand_relu",
    ]
    skips = [encoder.get_layer(name).output for name in skip_names]
    x = encoder.get_layer("block_16_project").output

    # New decoder: upsample, join each skip and apply two convolutions.
    for skip, filters in zip(reversed(skips), [256, 128, 64, 32]):
        x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
        x = layers.Concatenate()([x, skip])
        x = _conv_block(x, filters)

    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
    output = layers.Conv2D(
        num_classes, 1, padding="same", activation="softmax"
    )(x)

    return Model(encoder.input, output, name="unet_mobilenetv2_imagenet")


def build_unet(num_classes=2, pretrained=False, input_shape=(256, 768, 3)):
    """Return the pretrained or from-scratch U-Net."""
    if pretrained:
        return build_pretrained_unet(num_classes=num_classes, input_shape=input_shape)
    return build_full_unet(num_classes=num_classes, input_shape=input_shape)
