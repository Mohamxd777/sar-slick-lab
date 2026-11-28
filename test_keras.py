"""Regression checks for loss semantics, label decoding and checkpoint portability."""
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import tempfile
import unittest
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from data_io import COLORS, decode
from metrics import SegmentationLoss, confusion, scores
from models import UNet
from run import checkpoint_state, save_checkpoint, steps


class KerasMigrationTests(unittest.TestCase):
    def test_loss_uniform_logits_and_absent_classes(self):
        truth = tf.constant([[[0, 1, 2, 3, 4]]])
        logits = tf.Variable(tf.zeros((1, 1, 5, 5)))
        with tf.GradientTape() as tape:
            loss = SegmentationLoss([1] * 5)(truth, logits)
        self.assertAlmostEqual(float(loss), np.log(5) + .4, places=5)
        self.assertTrue(np.isfinite(tape.gradient(loss, logits).numpy()).all())
        absent = SegmentationLoss([1, 2, 3, 4, 5])(tf.zeros((1, 1, 5), tf.int32), logits)
        self.assertTrue(np.isfinite(float(absent)))
        self.assertAlmostEqual(float(SegmentationLoss()(truth, logits)), np.log(5), places=5)

    def test_weighted_ce_uses_sum_of_weights(self):
        target = tf.constant([[[0, 1]]])
        logits = tf.constant([[[[3., 0., 0., 0., 0.], [0., 1., 0., 0., 0.]]]])
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target, logits=logits).numpy().ravel()
        probabilities = tf.nn.softmax(logits, -1).numpy()
        truth = tf.one_hot(target, 5).numpy()
        support = truth.sum((0, 1, 2))
        dice = (2 * (probabilities * truth).sum((0, 1, 2)) + 1e-6) / (probabilities.sum((0, 1, 2)) + support + 1e-6)
        expected = (ce[0] + 4 * ce[1]) / 5 + .5 * (1 - dice[support > 0].mean())
        self.assertAlmostEqual(float(SegmentationLoss([1, 4, 1, 1, 1])(target, logits)), float(expected), places=5)

    def test_palette_and_dataset_confusion(self):
        ids = np.arange(5, dtype=np.uint8)[None]
        np.testing.assert_array_equal(decode(Image.fromarray(COLORS[ids])), ids)
        with self.assertRaises(ValueError):
            decode(Image.fromarray(np.full((2, 2, 3), 42, np.uint8)))
        target = np.array([0, 0, 1, 1])
        predicted = np.array([0, 1, 1, 1])
        result = scores(confusion(predicted, target))
        self.assertAlmostEqual(result["miou"], (1 / 2 + 2 / 3) / 2)
        self.assertEqual(result["iou"][2:], [None] * 3)

    def test_void_pixels_do_not_affect_loss_or_metrics(self):
        target = tf.constant([[[0, 255]]])
        logits = tf.constant([[[[3., 0., 0., 0., 0.], [0., 20., 0., 0., 0.]]]])
        for weights in (None, [1, 4, 2, 3, 5]):
            loss = SegmentationLoss(weights)
            self.assertAlmostEqual(float(loss(target, logits)),
                                   float(loss(target[:, :, :1], logits[:, :, :1])), places=5)
            self.assertEqual(float(loss(tf.fill((1, 1, 2), 255), logits)), 0.)
        matrix = confusion(np.array([0, 4]), np.array([0, 255]))
        self.assertEqual(int(matrix.sum()), 1)
        self.assertEqual(scores(matrix)["miou"], 1.)
        unknown = Image.fromarray(np.full((1, 1, 3), 42, np.uint8))
        self.assertEqual(int(decode(unknown, ignore_unknown=True)[0, 0]), 255)

    def test_checkpoint_restores_logits_optimizer_and_state(self):
        try:
            tf.config.threading.set_intra_op_parallelism_threads(2)
        except RuntimeError:
            # Another test may already have initialized TensorFlow's runtime.
            pass
        model = UNet(32)
        loss = SegmentationLoss([1, 2, 3, 4, 5])
        model.compile(optimizer=keras.optimizers.AdamW(.001), loss=loss)
        model.optimizer.build(model.trainable_variables)
        train_step, _ = steps(model, loss, model.optimizer)
        x = np.ones((1, 32, 32, 3), np.float32)
        train_step(x, np.zeros((1, 32, 32), np.int32))
        expected = model(x, training=False).numpy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latest.keras"
            save_checkpoint(path, model, {"epoch": 1})
            restored = keras.models.load_model(path)
            self.assertEqual(checkpoint_state(path), {"epoch": 1})
            self.assertEqual(int(restored.optimizer.iterations), 1)
            np.testing.assert_allclose(restored(x, training=False).numpy(), expected, atol=1e-5)
            for a, b in zip(model.optimizer.variables, restored.optimizer.variables):
                np.testing.assert_array_equal(a.numpy(), b.numpy())


if __name__ == "__main__":
    unittest.main()
