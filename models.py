"""Keras models. Inputs are RGB ImageNet-standardized NHWC; outputs are logits."""
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
from keras import layers as L, ops


@keras.saving.register_keras_serializable(package="SAR")
class ResNetInput(L.Layer):
    def call(self, x):
        rgb = (x * ops.convert_to_tensor([.229, .224, .225]) +
               ops.convert_to_tensor([.485, .456, .406])) * 255.
        return keras.applications.resnet.preprocess_input(rgb)


def conv(x, width, kernel=3, dilation=1, separable=False):
    layer = L.SeparableConv2D if separable else L.Conv2D
    x = layer(width, kernel, padding="same", dilation_rate=dilation, use_bias=False)(x)
    return L.ReLU()(L.GroupNormalization(groups=8)(x))


def double_conv(x, width):
    return conv(conv(x, width), width)


def resize(x, target):
    return L.Resizing(int(target.shape[1]), int(target.shape[2]), interpolation="bilinear")(x)


def UNet(size=256):
    inputs = L.Input((size, size, 3))
    x, skips = inputs, []
    for width in (24, 48, 96, 192):
        x = double_conv(x, width)
        skips.append(x)
        x = L.MaxPooling2D()(x)
    x = double_conv(x, 384)
    for width, skip in zip((192, 96, 48, 24), reversed(skips)):
        x = double_conv(L.Concatenate()([resize(x, skip), skip]), width)
    return keras.Model(inputs, L.Conv2D(5, 1, dtype="float32")(x), name="unet")


def DeepLabV3Plus(pretrained=True, size=256):
    # Keras Applications provides a verified ImageNet ResNet50 encoder.
    # Use its stride-16 stage; do not compare directly with the old ResNet18 run.
    inputs = L.Input((size, size, 3))
    backbone = keras.applications.ResNet50(include_top=False,
        weights="imagenet" if pretrained else None, input_shape=(size, size, 3))
    encoder = keras.Model(backbone.input, [backbone.get_layer("conv2_block3_out").output,
                                         backbone.get_layer("conv4_block6_out").output], name="resnet50_encoder")
    low, high = encoder(ResNetInput()(inputs))
    branches = [conv(high, 96, 1)]
    branches += [conv(high, 96, dilation=r, separable=True) for r in (3, 6, 9)]
    pooled = L.GlobalAveragePooling2D(keepdims=True)(high)
    branches.append(resize(conv(pooled, 96, 1), high))
    x = L.Dropout(.1)(conv(L.Concatenate()(branches), 96, 1))
    x = L.Concatenate()([resize(x, low), conv(low, 32, 1)])
    x = conv(conv(x, 96, separable=True), 96, separable=True)
    return keras.Model(inputs, resize(L.Conv2D(5, 1, dtype="float32")(x), inputs), name="deeplabv3plus")
