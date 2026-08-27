"""TensorFlow/Keras recreation of the LEMMA segmentation architecture.

Reference: Gakhar et al., "LEMMA: Laplacian pyramids for Efficient Marine
SeMAntic Segmentation", CVPRW 2026, Sec. 3 and Fig. 2.

The paper does not publish source code or every layer hyperparameter.  This
implementation follows the reported topology and channel widths, while making
the remaining choices explicit and configurable.
"""

from __future__ import annotations

from typing import Sequence

import tensorflow as tf



@tf.keras.utils.register_keras_serializable(package="lemma")
class InstanceNormalization(tf.keras.layers.Layer):
    """Channel-wise instance normalization without trainable affine terms.

    The manuscript identifies InstanceNorm but does not specify its affine
    configuration.  This deliberately compact variant is dependency-free.
    """

    def __init__(self, epsilon: float = 1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        mean, variance = tf.nn.moments(inputs, axes=[1, 2], keepdims=True)
        return (inputs - mean) * tf.math.rsqrt(variance + self.epsilon)

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


@tf.keras.utils.register_keras_serializable(package="lemma")
class LaplacianPyramid(tf.keras.layers.Layer):
    """Return [L1, L2, L3] for a depth-three Laplacian pyramid.

    L1 and L2 are high-frequency residuals at full and half resolution;
    L3 is the quarter-resolution low-pass residual.
    """

    def __init__(self, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.sigma = sigma

    def build(self, input_shape):
        # Burt-Adelson-style binomial low-pass filter, applied per RGB channel.
        kernel = tf.constant(
            [[1., 4., 6., 4., 1.], [4., 16., 24., 16., 4.],
             [6., 24., 36., 24., 6.], [4., 16., 24., 16., 4.],
             [1., 4., 6., 4., 1.]], dtype=self.dtype
        ) / 256.0
        channels = int(input_shape[-1])
        self.kernel = tf.tile(kernel[:, :, tf.newaxis, tf.newaxis], [1, 1, channels, 1])

    def _reduce(self, x: tf.Tensor) -> tf.Tensor:
        return tf.nn.depthwise_conv2d(x, self.kernel, strides=[1, 2, 2, 1], padding="SAME")

    @staticmethod
    def _expand(x: tf.Tensor, reference: tf.Tensor) -> tf.Tensor:
        return tf.image.resize(x, tf.shape(reference)[1:3], method="bilinear")

    def call(self, image: tf.Tensor) -> list[tf.Tensor]:
        low_1 = self._reduce(image)
        low_2 = self._reduce(low_1)
        l1 = image - self._expand(low_1, image)
        l2 = low_1 - self._expand(low_2, low_1)
        return [l1, l2, low_2]

    def get_config(self):
        return {**super().get_config(), "sigma": self.sigma}


def _conv(x: tf.Tensor, filters: int, name: str, transpose: bool = False) -> tf.Tensor:
    layer = tf.keras.layers.Conv2DTranspose if transpose else tf.keras.layers.Conv2D
    # The paper fixes 3x3 kernels and stride 1; transpose convolutions are the
    # exceptions used to move between pyramid resolutions.
    return layer(filters, 3, strides=2 if transpose else 1, padding="same", name=name)(x)


def _conv_lrelu(x: tf.Tensor, filters: int, name: str, *, norm: bool = False,
               transpose: bool = False) -> tf.Tensor:
    x = _conv(x, filters, name=f"{name}_conv", transpose=transpose)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2, name=f"{name}_lrelu")(x)
    return InstanceNormalization(name=f"{name}_in")(x) if norm else x


def _residual_block(x: tf.Tensor, channels: int, name: str) -> tf.Tensor:
    """Paper residual block: Conv -> LeakyReLU -> Conv + identity."""
    shortcut = x
    x = _conv(x, channels, name=f"{name}_conv1")
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2, name=f"{name}_lrelu")(x)
    x = _conv(x, channels, name=f"{name}_conv2")
    return tf.keras.layers.Add(name=f"{name}_add")([shortcut, x])


def _residual_chain(x: tf.Tensor, channels: int, count: int, name: str) -> tf.Tensor:
    if count < 0:
        raise ValueError("Residual-block counts must be non-negative.")
    for index in range(count):
        x = _residual_block(x, channels, name=f"{name}_res{index + 1}")
    return x


def build_lemma(
    input_shape: tuple[int | None, int | None, int] = (None, None, 3),
    num_classes: int = 2,
    residual_blocks: Sequence[int] = (6, 7, 4),
    name: str = "lemma",
) -> tf.keras.Model:
    """Build LEMMA and return per-pixel *logits* at the input resolution.

    Args:
        input_shape: ``(height, width, channels)``. Use spatial dimensions
            divisible by four so the paper's stride-2 transpose-convolution
            fusion paths align exactly with the pyramid levels.
        num_classes: Mask classes. Use 2 for the Oil Spill Drone task.
        residual_blocks: ``(NRBL, NRBM, NRBH)``. The paper selects (6, 7, 4)
            for Oil Spill and (7, 7, 1) for MaSTr1325.

    The exact ordering follows Eqs. (1)-(3): L3 is processed by the LFB;
    its features and an upsampled raw L3 are joined with L2 in the MFB; the
    resulting features are upsampled and joined with L1 for the HFB.
    """
    if len(residual_blocks) != 3:
        raise ValueError("residual_blocks must contain (NRBL, NRBM, NRBH).")
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    nrbl, nrbm, nrbh = (int(value) for value in residual_blocks)

    image = tf.keras.Input(shape=input_shape, name="image")
    l1, l2, l3 = LaplacianPyramid(name="laplacian_pyramid")(image)

    # Low-level feature branch (LFB): operates at L3 resolution.
    l3f = _conv_lrelu(l3, 16, "lfb_stem", norm=True)
    l3f = _conv_lrelu(l3f, 64, "lfb_expand")
    l3f = _residual_chain(l3f, 64, nrbl, "lfb")
    l3f = _conv_lrelu(l3f, 16, "lfb_project", norm=True)
    l3f = _conv_lrelu(l3f, num_classes, "lfb_output")

    # Upsample both L3 pathways to L2 resolution before fusion.
    l3f_up = _conv_lrelu(
        l3f, num_classes, "lfb_upsample", transpose=True
    )

    l3_up = _conv_lrelu(
        l3, num_classes, "l3_upsample", transpose=True
    )

    # Middle feature branch (MFB), operating at L2 resolution.
    mfb_input = tf.keras.layers.Concatenate(name="mfb_concat_l2_l3")([l2, l3f_up, l3_up])
    mfb = _conv_lrelu(mfb_input, 64, "mfb_stem")
    mfb = _residual_chain(mfb, 64, nrbm, "mfb")
    mfb = _conv_lrelu(mfb, num_classes, "mfb_output")
    mfb = tf.keras.layers.Concatenate(name="mfb_concat_lfb")([mfb, l3f_up])
    mfb_up = _conv_lrelu(mfb, num_classes, "mfb_upsample", transpose=True)

    # High feature branch (HFB): paper reports 16-channel residual processing.
    hfb_input = tf.keras.layers.Concatenate(name="hfb_concat_l1_mfb")([l1, mfb_up])
    hfb = _conv_lrelu(hfb_input, 16, "hfb_stem")
    hfb = _residual_chain(hfb, 16, nrbh, "hfb")
    logits = _conv_lrelu(hfb, num_classes, "segmentation_logits")
    return tf.keras.Model(image, logits, name=name)


def segmentation_probabilities(logits: tf.Tensor) -> tf.Tensor:
    """Convert LEMMA logits to a categorical segmentation distribution."""
    return tf.nn.softmax(logits, axis=-1)


if __name__ == "__main__":
    model = build_lemma(
        input_shape=(512, 512, 3),
        num_classes=2,
        residual_blocks=(6, 7, 4),
    )

    model.summary()

    # Test one dummy image
    dummy_input = tf.random.uniform((1, 512, 512, 3))
    output = model(dummy_input)

    print("\nModel test successful!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
