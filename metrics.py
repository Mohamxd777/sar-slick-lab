"""Keras segmentation losses and dataset-level confusion metrics."""
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import tensorflow as tf
import numpy as np


@keras.saving.register_keras_serializable(package="SAR")
class SegmentationLoss(keras.losses.Loss):
    def __init__(self, weights=None, name="segmentation_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.class_weights = None if weights is None else [float(w) for w in weights]

    def call(self, target, logits):
        logits = tf.cast(logits, tf.float32)
        target = tf.cast(target, tf.int32)
        valid = target != 255
        target = tf.where(valid, target, 0)
        pixel_mask = tf.cast(valid, tf.float32)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target, logits=logits)
        if self.class_weights is None:
            return tf.math.divide_no_nan(tf.reduce_sum(ce * pixel_mask), tf.reduce_sum(pixel_mask))
        weights = tf.gather(tf.constant(self.class_weights, tf.float32), target) * pixel_mask
        ce = tf.math.divide_no_nan(tf.reduce_sum(ce * weights), tf.reduce_sum(weights))
        probabilities = tf.nn.softmax(logits, axis=-1) * pixel_mask[..., None]
        truth = tf.one_hot(target, 5) * pixel_mask[..., None]
        support = tf.reduce_sum(truth, (0, 1, 2))
        intersection = tf.reduce_sum(probabilities * truth, (0, 1, 2))
        overlap = (2 * intersection + 1e-6) / (tf.reduce_sum(probabilities, (0, 1, 2)) + support + 1e-6)
        present = tf.cast(support > 0, tf.float32)
        dice = tf.math.divide_no_nan(tf.reduce_sum(overlap * present), tf.reduce_sum(present))
        return ce + .5 * (1 - dice) * tf.cast(tf.reduce_any(valid), tf.float32)

    def get_config(self):
        return {**super().get_config(), "weights": self.class_weights}


def objective(logits, target, weights=None):
    return SegmentationLoss(weights)(target, logits)


def confusion(predicted, target):
    target, predicted = np.asarray(target), np.asarray(predicted)
    valid = target != 255
    return np.bincount((5 * target[valid] + predicted[valid]).ravel(), minlength=25).reshape(5, 5)


def scores(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    correct = matrix.diagonal()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    union = actual + predicted - correct
    iou = [float(a / b) if b else None for a, b in zip(correct, union)]
    dice = [float(2 * a / b) if b else None for a, b in zip(correct, actual + predicted)]
    return {"miou": sum(v for v in iou if v is not None) / max(1, int((union > 0).sum())),
            "iou": iou, "dice": dice, "accuracy": float(correct.sum() / matrix.sum()) if matrix.sum() else 0.,
            "confusion": matrix.astype(np.int64).tolist()}
