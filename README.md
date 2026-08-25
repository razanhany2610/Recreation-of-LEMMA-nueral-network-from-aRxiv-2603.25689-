# Recreation-of-LEMMA-nueral-network-from-aRxiv-2603.25689-
Recreation of LEMMA nueral network from LEMMA: Laplacian pyramids for Efficient Marine SeMAntic Segmentation done as part of a research project at the American University of Sharjah




# TensorFlow LEMMA recreation

This is a Keras recreation of the architecture in *LEMMA: Laplacian pyramids for Efficient Marine SeMAntic Segmentation* (Gakhar et al., CVPRW 2026), based on its Figure 2 and Section 3.

It builds a three-level Laplacian pyramid, processes the coarsest level in a low-level branch (64-channel residual blocks), merges it with the middle pyramid level in another 64-channel branch, then refines the full-resolution level in a 16-channel high-level branch.

## Use

```bash
pip install -r requirements.txt
python train_example.py
```

Or import it directly:

```python
from lemma import build_lemma, segmentation_probabilities

model = build_lemma(
    input_shape=(512, 512, 3),
    num_classes=2,
    residual_blocks=(6, 7, 4),  # Oil Spill Drone configuration
)
logits = model(images)
probabilities = segmentation_probabilities(logits)
```

Use input heights and widths divisible by four (for example `512x512` or the paper's `1920x1080`) so the two stride-2 transpose-convolution paths align with the Laplacian levels.

The model returns logits, so train it with `SparseCategoricalCrossentropy(from_logits=True)` or focal loss. Use `tf.argmax(logits, axis=-1)` for predicted class IDs.

## Paper-specific settings reproduced

- Pyramid: three levels `L1`, `L2`, `L3`, formed by blur/reduce and Laplacian residuals.
- Residual unit: `3x3 Conv -> LeakyReLU -> 3x3 Conv + identity`.
- LFB/MFB residual width: 64 channels; HFB residual width: 16 channels.
- Oil Spill Drone: `residual_blocks=(6, 7, 4)`, batch size 8, Adam, 300 epochs, focal loss.
- MaSTr1325: `residual_blocks=(7, 7, 1)`.

## Reproduction assumptions

The paper does not state the exact Gaussian kernel, LeakyReLU slope, InstanceNorm affine setting, convolution bias policy, padding convention, input resizing/cropping policy, learning rate/schedule, or released weights/source code. This implementation uses a standard normalized 5x5 binomial Gaussian kernel, slope `0.2`, non-affine instance normalization, same padding, and stride-2 transpose convolutions for the two explicitly described upsampling operations. These choices are exposed in readable code so they can be adjusted if the authors release an official implementation.

Also, Figure 2 labels the intermediate projection paths by `nc` (number of classes). This recreation follows that drawing, using `num_classes` channels for those projection paths. The final tensor is logits; softmax is intentionally kept outside the model for numerically stable training.