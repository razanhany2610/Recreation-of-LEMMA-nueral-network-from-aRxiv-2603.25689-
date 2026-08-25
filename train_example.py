"""Minimal Oil Spill-style training example for the LEMMA recreation."""

import tensorflow as tf

from lemma import build_lemma


def sparse_focal_loss(gamma: float = 2.0, alpha: float | None = None):
    """Sparse multiclass focal loss, matching the paper's selected loss type."""
    def loss(labels, logits):
        labels = tf.cast(labels, tf.int32)
        if labels.shape.rank == logits.shape.rank:
            labels = tf.squeeze(labels, axis=-1)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits)
        probability = tf.exp(-ce)
        value = tf.pow(1.0 - probability, gamma) * ce
        return alpha * value if alpha is not None else value
    return loss


# For the paper's oil-spill setup: two semantic classes and NRBL/NRBM/NRBH=6/7/4.
model = build_lemma(input_shape=(512, 512, 3), num_classes=2, residual_blocks=(6, 7, 4))
model.compile(optimizer=tf.keras.optimizers.Adam(), loss=sparse_focal_loss(), metrics=["accuracy"])

# Images must be float32 RGB tensors scaled consistently with the training set;
# masks must contain integer class IDs shaped [batch, height, width, 1] or [batch, height, width].
# model.fit(train_images, train_masks, validation_data=(valid_images, valid_masks), batch_size=8, epochs=300)
