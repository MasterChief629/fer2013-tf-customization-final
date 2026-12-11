from typing import Any

import tensorflow as tf
import keras
from keras import layers

def _is_dense(y_true, k):
    """True when y_true is already (B, k), i.e. one-hot or soft labels."""
    s = y_true.shape
    return s.rank is not None and s.rank >= 2 and s[-1] == k


def _one_hot(y_true, k):
    y_true = tf.convert_to_tensor(y_true)
    if _is_dense(y_true, k):
        return tf.cast(y_true, tf.float32)
    return tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), k, dtype=tf.float32)


def _class_ids(y_true, k):
    y_true = tf.convert_to_tensor(y_true)
    if _is_dense(y_true, k):
        return tf.argmax(y_true, axis=-1, output_type=tf.int32)
    return tf.cast(tf.reshape(y_true, [-1]), tf.int32)


#=======================================================================
#                            Losses
#=======================================================================

@keras.utils.register_keras_serializable(package="fer2013")
class LabelSmoothingCrossEntropy(keras.losses.Loss):
    """CE on logits with label smoothing: targets = (1 - eps) * onehot + eps / K.

    Uses log_softmax (logsumexp inside), so it is stable for large logits.
    """

    def __init__(self, eps: float = 0.1, name: str = "label_smoothing_ce", **kwargs):
        if not 0.0 <= eps <= 0.2:
            raise ValueError(f"eps must be in [0, 0.2], got {eps}.")
        super().__init__(name=name, **kwargs)
        self.eps = float(eps)

    def call(self, y_true, y_pred):
        logits = tf.cast(y_pred, tf.float32)  # float32 math even under mixed_float16
        k = logits.shape[-1]
        targets = _one_hot(y_true, k) * (1.0 - self.eps) + self.eps / k
        log_probs = tf.nn.log_softmax(logits, axis=-1)
        return -tf.reduce_sum(targets * log_probs, axis=-1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "eps": self.eps}


@keras.utils.register_keras_serializable(package="fer2013")
class FocalLossMulticlass(keras.losses.Loss):
    """Focal loss on logits: FL = -alpha_t * (1 - p_t)^gamma * log(p_t).

    alpha: None, or a per-class weight sequence of length K.
    log(p_t) comes from log_softmax and p_t = exp(log p_t), so nothing is clipped or log(0)'d.
    """

    def __init__(self, alpha=None, gamma: float = 2.0, name: str = "focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = None if alpha is None else [float(a) for a in alpha]
        self.gamma = float(gamma)

    def call(self, y_true, y_pred):
        logits = tf.cast(y_pred, tf.float32)
        k = logits.shape[-1]
        onehot = _one_hot(y_true, k)

        log_pt = tf.reduce_sum(onehot * tf.nn.log_softmax(logits, axis=-1), axis=-1)
        pt = tf.exp(log_pt)
        modulator = tf.pow(tf.maximum(1.0 - pt, 0.0), self.gamma)

        loss = -modulator * log_pt
        if self.alpha is not None:
            if len(self.alpha) != k:
                raise ValueError(f"alpha has {len(self.alpha)} entries, expected {k}.")
            loss *= tf.reduce_sum(onehot * tf.constant(self.alpha, tf.float32), axis=-1)
        return loss

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "alpha": self.alpha, "gamma": self.gamma}


#=======================================================================
#                            Metrics
#=======================================================================

@keras.utils.register_keras_serializable(package="fer2013")
class MacroF1(keras.metrics.Metric):
    """Streaming macro F1: per-class TP/FP/FN accumulated across batches, F1 averaged over classes."""

    def __init__(self, num_classes: int = 7, name: str = "macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tp = self.add_weight(name="tp", shape=(num_classes,), initializer="zeros")
        self.fp = self.add_weight(name="fp", shape=(num_classes,), initializer="zeros")
        self.fn = self.add_weight(name="fn", shape=(num_classes,), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        k = self.num_classes
        t = tf.one_hot(_class_ids(y_true, k), k)
        p = tf.one_hot(tf.argmax(y_pred, axis=-1, output_type=tf.int32), k)
        w = 1.0 if sample_weight is None else tf.reshape(tf.cast(sample_weight, tf.float32), [-1, 1])
        self.tp.assign_add(tf.reduce_sum(t * p * w, axis=0))
        self.fp.assign_add(tf.reduce_sum((1.0 - t) * p * w, axis=0))
        self.fn.assign_add(tf.reduce_sum(t * (1.0 - p) * w, axis=0))

    def result(self):
        f1 = tf.math.divide_no_nan(2.0 * self.tp, 2.0 * self.tp + self.fp + self.fn)
        return tf.reduce_mean(f1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "num_classes": self.num_classes}


@keras.utils.register_keras_serializable(package="fer2013")
class TopKAccuracy(keras.metrics.Metric):
    """Streaming top-k accuracy on logits or probabilities (ranking is the same either way)."""

    def __init__(self, k: int = 1, num_classes: int = 7, name: str | None = None, **kwargs):
        super().__init__(name=name or f"top{k}_acc", **kwargs)
        self.k, self.num_classes = k, num_classes
        self.total = self.add_weight(name="total", shape=(), initializer="zeros")
        self.count = self.add_weight(name="count", shape=(), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        ids = _class_ids(y_true, self.num_classes)
        hits = tf.cast(tf.math.in_top_k(ids, tf.cast(y_pred, tf.float32), self.k), tf.float32)
        w = tf.ones_like(hits) if sample_weight is None else tf.reshape(tf.cast(sample_weight, tf.float32), [-1])
        self.total.assign_add(tf.reduce_sum(hits * w))
        self.count.assign_add(tf.reduce_sum(w))

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "k": self.k, "num_classes": self.num_classes}


