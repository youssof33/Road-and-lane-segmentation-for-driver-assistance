"""FCN-8s builders in TensorFlow/Keras.

Two variants are provided:

* ``pretrained=False``: small custom FCN trained from scratch (full model).
* ``pretrained=True``: FCN-8s with an ImageNet-pretrained VGG16 encoder.

The encoder of the fine-tuning variant is frozen; only the new FCN decoder is
trained.
"""

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import VGG16


def _conv_block(x, filters):
    """Two 3x3 convolution + ReLU layers."""
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def _decoder_block(x, filters):
    """Normalize frozen VGG16 features, then apply a 3x3 convolution."""
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def build_full_fcn(num_classes=2, input_shape=(256, 768, 3)):
    """Small custom FCN-8 style network trained from scratch."""
    # Encoder: five convolution + pooling stages.
    inputs = layers.Input(shape=input_shape)

    c1 = _conv_block(inputs, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = _conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    c3 = _conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)

    c4 = _conv_block(p3, 128)
    p4 = layers.MaxPooling2D()(c4)

    c5 = _conv_block(p4, 128)
    p5 = layers.MaxPooling2D()(c5)

    # Decoder: score the last three feature maps and add skip connections.
    score5 = layers.Conv2D(num_classes, 1, padding="same")(p5)
    up5 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(score5)

    score4 = layers.Conv2D(num_classes, 1, padding="same")(p4)
    add4 = layers.Add()([up5, score4])
    up4 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(add4)

    score3 = layers.Conv2D(num_classes, 1, padding="same")(p3)
    add3 = layers.Add()([up4, score3])

    output = layers.UpSampling2D(size=(8, 8), interpolation="bilinear")(add3)
    output = layers.Softmax(axis=-1)(output)

    return Model(inputs, output, name="fcn_custom_from_scratch")


def build_pretrained_fcn(num_classes=2, input_shape=(256, 768, 3)):
    """FCN-8s with a frozen ImageNet-pretrained VGG16 encoder."""
    # Frozen VGG16 encoder loaded with ImageNet weights.
    encoder = VGG16(include_top=False, weights="imagenet", input_shape=input_shape)
    encoder.trainable = False

    # Use pool3, pool4 and pool5 features for the skip connections.
    p3 = encoder.get_layer("block3_pool").output
    p4 = encoder.get_layer("block4_pool").output
    p5 = encoder.get_layer("block5_pool").output

    # Normalize and project the frozen encoder features before scoring them.
    p3 = _decoder_block(p3, 64)
    p4 = _decoder_block(p4, 64)
    p5 = _decoder_block(p5, 128)

    # New FCN decoder trained on top of the frozen encoder.
    score5 = layers.Conv2D(num_classes, 1, padding="same")(p5)
    up5 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(score5)

    score4 = layers.Conv2D(num_classes, 1, padding="same")(p4)
    add4 = layers.Add()([up5, score4])
    up4 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(add4)

    score3 = layers.Conv2D(num_classes, 1, padding="same")(p3)
    add3 = layers.Add()([up4, score3])

    output = layers.UpSampling2D(size=(8, 8), interpolation="bilinear")(add3)
    output = layers.Softmax(axis=-1)(output)

    return Model(encoder.input, output, name="fcn8_vgg16_imagenet")


def build_fcn8(num_classes=2, pretrained=False, input_shape=(256, 768, 3)):
    """Return the pretrained or from-scratch FCN."""
    if pretrained:
        return build_pretrained_fcn(num_classes=num_classes, input_shape=input_shape)
    return build_full_fcn(num_classes=num_classes, input_shape=input_shape)
