"""Reusable TensorFlow/Keras models and custom layers for FER-2013."""

from __future__ import annotations

from typing import Any

import tensorflow as tf


keras = tf.keras
Layer = keras.layers.Layer


def _validate_model_options(num_classes: int, dropout_rate: float):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in the range [0, 1).")


def _activation_layer(name: str, **kwargs):
    activations: dict[str, type[Layer]] = {
        "relu": keras.layers.ReLU,
        "swish": Swish,
        "hard_swish": HardSwish,
    }
    try:
        cls = activations[name.lower()]
    except KeyError as error:
        raise ValueError(f"activation must be one of: {', '.join(activations)}.") from error
    return cls(**kwargs)




#=======================================================================
#                            ACTIVATIONS
#=======================================================================

@keras.utils.register_keras_serializable(package="fer2013")
class Swish(Layer):

    def __init__(self, learnable_beta: bool = False, **kwargs: Any):
        super().__init__(**kwargs)
        self.learnable_beta = learnable_beta

    def build(self, input_shape):
        if self.learnable_beta:
            self.log_beta = self.add_weight(
                name="log_beta",
                shape=(),
                initializer=keras.initializers.Zeros(),
            )

    def call(self, x: tf.Tensor):
        beta = (
            tf.exp(tf.cast(self.log_beta, x.dtype))
            if self.learnable_beta else 1.0
        )
        return x * tf.sigmoid(beta * x)

    def get_config(self):
        config = super().get_config()
        config.update({"learnable_beta": self.learnable_beta})
        return config


@tf.custom_gradient
def _hard_swish(inputs: tf.Tensor):
    output = inputs * tf.nn.relu6(inputs + 3.0) / 6.0

    def gradient(upstream: tf.Tensor):
        slope = tf.where(
            inputs <= -3.0,
            tf.zeros_like(inputs),
            tf.where(
                inputs >= 3.0,
                tf.ones_like(inputs),
                inputs / 3.0 + 0.5,
            ),
        )
        return upstream * slope

    return output, gradient


@keras.utils.register_keras_serializable(package="fer2013")
class HardSwish(Layer):
    """Hard-Swish activation with its piecewise analytical gradient."""

    def call(self, inputs: tf.Tensor):
        return _hard_swish(inputs)



#=======================================================================
#                              Layers
#=======================================================================

@keras.utils.register_keras_serializable(package="fer2013")
class ResidualConv(Layer):
    """Channel-preserving residual conv: y = x + alpha * Dropout(BN(Act(Conv(x)))), alpha = exp(log_alpha)."""

    def __init__(self, activation: str = "swish", dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.activation_name = activation
        self.dropout = dropout

    def build(self, input_shape):
        channels = input_shape[-1]
        if channels is None:
            raise ValueError("ResidualConv requires a known channel dimension.")
        policy = self.dtype_policy

        self.conv = keras.layers.Conv2D(
            int(channels), 3, padding="same", use_bias=False,
            kernel_initializer="he_normal", dtype=policy,
        )
        self.act = _activation_layer(self.activation_name, dtype=policy)
        self.bn = keras.layers.BatchNormalization(dtype=policy)
        self.drop = keras.layers.Dropout(self.dropout, dtype=policy)

        for layer in (self.conv, self.act, self.bn):
            layer.build(input_shape)

        self.log_alpha = self.add_weight(
            name="log_alpha", shape=(),
            initializer=keras.initializers.Constant(-2.0), trainable=True,
        )

    def call(self, inputs, training=None):
        residual = self.conv(inputs)
        residual = self.act(residual)
        residual = self.bn(residual, training=training)
        residual = self.drop(residual, training=training)
        scale = tf.exp(tf.cast(self.log_alpha, residual.dtype))
        return tf.cast(inputs, residual.dtype) + scale * residual

    def get_config(self):
        return {
            **super().get_config(),
            "activation": self.activation_name,
            "dropout": self.dropout,
        }


@keras.utils.register_keras_serializable(package="fer2013")
class SqueezeExcite2D(Layer):
    """Channel attention: GAP -> Dense(C/r) -> Act -> Dense(C) -> sigmoid gate, times the input."""

    def __init__(self, ratio: int = 16, activation: str = "swish", **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio
        self.activation_name = activation

    def build(self, input_shape):
        channels = input_shape[-1]
        if channels is None:
            raise ValueError("SqueezeExcite2D requires known input channels.")
        channels = int(channels)
        hidden = max(channels // self.ratio, 4)
        policy = self.dtype_policy

        self.reduce = keras.layers.Dense(hidden, kernel_initializer="he_normal", dtype=policy)
        self.act = _activation_layer(self.activation_name, dtype=policy)
        self.expand = keras.layers.Dense(channels, dtype=policy)

        self.reduce.build((None, 1, 1, channels))
        self.act.build((None, 1, 1, hidden))
        self.expand.build((None, 1, 1, hidden))

    def call(self, inputs):
        squeezed = tf.reduce_mean(inputs, axis=(1, 2), keepdims=True)
        gates = self.act(self.reduce(squeezed))
        gates = tf.sigmoid(self.expand(gates))
        return inputs * tf.cast(gates, inputs.dtype)

    def get_config(self):
        return {
            **super().get_config(),
            "ratio": self.ratio,
            "activation": self.activation_name,
        }


#=======================================================================
#                            Models
#=======================================================================

layers = keras.layers
NUM_CLASSES = 7
INPUT_SHAPE = (48, 48, 1)
BLOCK_DROPOUT = 0.1
HEAD_DROPOUT = 0.3
SE_RATIO = 16

def get_activation(name: str, **kwargs):
    return _activation_layer(name, **kwargs)

def conv_bn_act(x, filters, act, strides=1, separable=False):
    """Conv -> BN -> Act (optionally a depthwise-separable conv)."""
    if separable:
        x = layers.SeparableConv2D(
            filters, 3, strides=strides, padding="same", use_bias=False,
            depthwise_initializer="he_normal", pointwise_initializer="he_normal",
        )(x)
    else:
        x = layers.Conv2D(
            filters, 3, strides=strides, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )(x)
    x = layers.BatchNormalization()(x)
    return get_activation(act)(x)


def build_cnn(act="relu", res_se=False, mean=0.0, std=1.0, widths=(24, 48, 96, 192), separable=False):
    """Custom CNN with optional residual and squeeze-excite blocks."""
    _validate_model_options(NUM_CLASSES, HEAD_DROPOUT)
    inp = keras.Input(INPUT_SHAPE)
    x = layers.Normalization(mean=mean, variance=std ** 2)(inp)
    for i, w in enumerate(widths):
        x = conv_bn_act(x, w, act, separable=separable and i > 0)
        if res_se:
            x = ResidualConv(act, dropout=BLOCK_DROPOUT)(x)
            x = SqueezeExcite2D(SE_RATIO, act)(x)
        else:
            x = conv_bn_act(x, w, act, separable=separable and i > 0)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(BLOCK_DROPOUT)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(HEAD_DROPOUT)(x)
    # float32 logits keep the loss stable under mixed precision
    out = layers.Dense(NUM_CLASSES, dtype="float32")(x)
    return keras.Model(inp, out, name="custom_net" if res_se else "baseline_cnn")
 
 
# ----------------------------- Transfer learning ----------------------
 
_BACKBONES = {
    "mobilenetv2": keras.applications.MobileNetV2,
    "efficientnetb0": keras.applications.EfficientNetB0,
    "resnet50": keras.applications.ResNet50,
}
 
 
def _to_backbone_input(x, key):
    """Map [0, 1] pixels to what each backbone expects."""
    if key == "mobilenetv2":                       # expects [-1, 1]
        return layers.Rescaling(2.0, offset=-1.0)(x)
    x = layers.Rescaling(255.0)(x)                 # the others expect 0-255
    if key == "resnet50":                          # RGB->BGR + mean subtraction
        x = layers.Lambda(keras.applications.resnet50.preprocess_input)(x)
    return x                                       # EfficientNet rescales internally
 
 
def build_transfer(backbone="mobilenetv2", size=224, weights="imagenet",
                   num_classes=NUM_CLASSES, dropout=0.3):
    """Frozen ImageNet backbone on (size, size, 3) inputs in [0, 1] -> GAP -> Dropout -> Dense(7) logits."""
    key = backbone.lower()
    if key not in _BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(_BACKBONES)}.")
    _validate_model_options(num_classes, dropout)
    inp = keras.Input((size, size, 3))
    x = _to_backbone_input(inp, key)
    base = _BACKBONES[key](include_top=False, weights=weights,
                           input_shape=(size, size, 3), name="backbone")
    base.trainable = False
    x = base(x, training=False)  # BatchNorm stays in inference mode, also while fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, dtype="float32")(x)
    return keras.Model(inp, out, name=f"transfer_{key}")
 
 
def unfreeze_top(model, n=40):
    """Fine-tuning: make the last n backbone layers trainable, except BatchNorm.
 
    Recompile afterwards with a much lower learning rate.
    """
    base = model.get_layer("backbone")
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= len(base.layers) - n
                           and not isinstance(layer, layers.BatchNormalization))
    return model
 
 
def get_model(kind: str, **kwargs):
    builders = {
        "baseline": lambda **kw: build_cnn(res_se=False, **kw),
        "custom": lambda **kw: build_cnn(res_se=True, **kw),
        "transfer": build_transfer,
    }
    if kind not in builders:
        raise ValueError(f"kind must be one of: {', '.join(builders)}.")
    return builders[kind](**kwargs)