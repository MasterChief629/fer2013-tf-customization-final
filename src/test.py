"""Unit + smoke tests for model.py (no dataset needed): shapes, numerical sanity, gradient flow, serialization."""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

# works from tests/ (with model.py in ../src) or with this file next to model.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import (NUM_CLASSES, HardSwish, ResidualConv, SqueezeExcite2D, Swish, _activation_layer,
                   _hard_swish, _validate_model_options, build_cnn, build_transfer, get_model, unfreeze_top)

keras = tf.keras
layers = keras.layers


@pytest.fixture(autouse=True)
def _seed():
    keras.utils.set_random_seed(0)


@contextlib.contextmanager
def mixed_precision():
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        yield
    finally:
        keras.mixed_precision.set_global_policy("float32")


def grads(layer, x):
    """Gradients of sum(layer(x)) w.r.t. the input and the layer's trainable weights."""
    x = tf.Variable(x)
    with tf.GradientTape() as tape:
        y = layer(x, training=True)
        total = tf.reduce_sum(y)
    return y, tape.gradient(total, [x, *layer.trainable_weights])


def random_batch(n=32, size=48):
    x = np.random.rand(n, size, size, 1).astype("float32")
    y = tf.one_hot(np.random.randint(0, NUM_CLASSES, n), NUM_CLASSES)
    return x, y


# ----------------------------------------------------------------------
#                              activations
# ----------------------------------------------------------------------

def test_swish_forward_and_learnable_beta_grad():
    x = tf.random.normal((4, 8, 8, 3))
    np.testing.assert_allclose(Swish()(x), tf.nn.silu(x), atol=1e-6)
    plain = Swish()
    plain(x)
    assert plain.count_params() == 0
    # log_beta starts at 0 -> beta = 1, so it matches plain swish until trained
    np.testing.assert_allclose(Swish(learnable_beta=True)(x), tf.nn.silu(x), atol=1e-6)
    y, g = grads(Swish(learnable_beta=True), x)
    assert y.shape == x.shape and len(g) == 2 and all(np.isfinite(t).all() for t in g)


def test_hard_swish_custom_gradient_matches_autodiff():
    x = tf.constant(np.linspace(-5, 5, 101, dtype=np.float32))
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        y_custom = _hard_swish(x)
        y_ref = x * tf.nn.relu6(x + 3) / 6
    np.testing.assert_allclose(y_custom, y_ref, atol=1e-6)
    # skip the kinks at +-3 where the derivative is not unique
    away = np.abs(np.abs(x.numpy()) - 3) > 1e-3
    np.testing.assert_allclose(tape.gradient(y_custom, x).numpy()[away], tape.gradient(y_ref, x).numpy()[away],
                               atol=1e-6)
    assert HardSwish()(x).shape == x.shape


def test_activation_factory():
    assert isinstance(_activation_layer("relu"), layers.ReLU)
    assert isinstance(_activation_layer("SWISH"), Swish)
    assert isinstance(_activation_layer("hard_swish"), HardSwish)
    with pytest.raises(ValueError):
        _activation_layer("gelu")


# ----------------------------------------------------------------------
#                                layers
# ----------------------------------------------------------------------

@pytest.mark.parametrize("act", ["relu", "swish", "hard_swish"])
def test_residual_conv_and_se_shapes_and_grads(act):
    x = tf.random.normal((2, 12, 12, 32))
    for layer in (ResidualConv(act), SqueezeExcite2D(16, act)):
        y, g = grads(layer, x)
        assert y.shape == x.shape
        assert all(t is not None and np.isfinite(t).all() for t in g)


def test_residual_conv_starts_near_identity():
    x = tf.random.normal((2, 12, 12, 32))
    layer = ResidualConv("swish")
    y = layer(x, training=False)
    assert abs(float(layer.log_alpha) + 2.0) < 1e-6  # alpha = exp(-2) ~ 0.135
    assert float(tf.reduce_mean(tf.abs(y - x))) < 0.5


def test_se_gates_only_attenuate():
    x = tf.random.normal((2, 12, 12, 32))
    y = SqueezeExcite2D(16, "swish")(x)
    assert np.all(np.abs(y.numpy()) <= np.abs(x.numpy()) + 1e-6)  # sigmoid gates lie in (0, 1)


def test_se_handles_few_channels():
    x = tf.random.normal((2, 6, 6, 8))  # 8 // 16 = 0 -> hidden is clamped to 4
    assert SqueezeExcite2D(16)(x).shape == x.shape


def test_layers_mixed_precision():
    with mixed_precision():
        x = tf.random.normal((2, 8, 8, 16))
        for layer in (ResidualConv(), SqueezeExcite2D(), Swish(learnable_beta=True), HardSwish()):
            y = layer(x)
            assert y.dtype == tf.float16 and np.isfinite(y.numpy()).all()


def test_layer_config_roundtrip():
    r = ResidualConv.from_config(ResidualConv("hard_swish", dropout=0.25).get_config())
    assert (r.activation_name, r.dropout) == ("hard_swish", 0.25)
    s = SqueezeExcite2D.from_config(SqueezeExcite2D(8, "relu").get_config())
    assert (s.ratio, s.activation_name) == (8, "relu")
    assert Swish.from_config(Swish(learnable_beta=True).get_config()).learnable_beta is True


def test_validate_model_options():
    _validate_model_options(7, 0.3)
    for bad in [(1, 0.3), (7, -0.1), (7, 1.0)]:
        with pytest.raises(ValueError):
            _validate_model_options(*bad)


# ----------------------------------------------------------------------
#                       baseline CNN / CustomNet
# ----------------------------------------------------------------------

@pytest.mark.parametrize("act,res_se", [("relu", False), ("swish", True), ("hard_swish", True)])
def test_build_cnn_structure(act, res_se):
    widths = (8, 16, 32)
    model = build_cnn(act, res_se, 0.5, 0.25, widths=widths)
    assert model.input_shape == (None, 48, 48, 1) and model.output_shape == (None, NUM_CLASSES)
    assert model.layers[-1].get_config()["activation"] == "linear"  # logits, not probabilities
    assert sum(isinstance(l, ResidualConv) for l in model.layers) == (len(widths) if res_se else 0)
    assert sum(isinstance(l, SqueezeExcite2D) for l in model.layers) == (len(widths) if res_se else 0)
    assert model.name == ("custom_net" if res_se else "baseline_cnn")


def test_build_cnn_normalization_uses_given_stats():
    model = build_cnn(mean=0.5, std=0.25, widths=(8, 16))
    norm = next(l for l in model.layers if isinstance(l, layers.Normalization))
    out = norm(tf.constant([[[[0.5]]], [[[0.75]]]]))
    np.testing.assert_allclose(out.numpy().ravel(), [0.0, 1.0], atol=1e-5)


def test_build_cnn_separable_option():
    model = build_cnn("swish", True, widths=(8, 16, 32), separable=True)
    kinds = [type(l) for l in model.layers]
    assert layers.SeparableConv2D in kinds
    assert model.count_params() < build_cnn("swish", True, widths=(8, 16, 32)).count_params()


def test_build_cnn_rejects_unknown_activation():
    with pytest.raises(ValueError):
        build_cnn("gelu")


def test_layer_ablation_is_parameter_matched():
    # ResidualConv + SE replaces the second Conv-BN-Act and adds only ~1% parameters
    ratio = build_cnn(res_se=True).count_params() / build_cnn(res_se=False).count_params()
    assert abs(ratio - 1) < 0.05


def test_cnn_mixed_precision_outputs_float32_logits():
    with mixed_precision():
        model = build_cnn("swish", True, widths=(8, 16))
        out = model(random_batch(4)[0])
    assert out.dtype == tf.float32 and np.isfinite(out.numpy()).all()


@pytest.mark.parametrize("act,res_se", [("relu", False), ("swish", True), ("hard_swish", True)])
def test_gradients_reach_every_trainable_weight(act, res_se):
    model = build_cnn(act, res_se, widths=(8, 16))
    x, y = random_batch(16)
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True)
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
    g = tape.gradient(loss, model.trainable_weights)
    assert all(t is not None and np.isfinite(tf.convert_to_tensor(t)).all() for t in g)


@pytest.mark.parametrize("act,res_se", [("relu", False), ("swish", True), ("hard_swish", True)])
def test_smoke_train_step(act, res_se):
    x, y = random_batch(64)
    model = build_cnn(act, res_se, 0.5, 0.25, widths=(8, 16))
    model.compile("adam", keras.losses.CategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    history = model.fit(x, y, batch_size=16, epochs=1, verbose=0)
    assert np.isfinite(history.history["loss"][0])


def test_custom_model_save_and_load(tmp_path):
    model = build_cnn("hard_swish", True, widths=(8, 16))
    x, _ = random_batch(4)
    path = tmp_path / "custom.keras"
    model.save(path)
    restored = keras.models.load_model(path)  # custom layers are registered under package "fer2013"
    np.testing.assert_allclose(model.predict(x, verbose=0), restored.predict(x, verbose=0), atol=1e-5)


# ----------------------------------------------------------------------
#                          transfer learning
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backbone", ["mobilenetv2", "efficientnetb0", "resnet50"])
def test_build_transfer_frozen_backbone(backbone):
    model = build_transfer(backbone, size=96, weights=None)
    assert model.input_shape == (None, 96, 96, 3) and model.output_shape == (None, NUM_CLASSES)
    assert model.get_layer("backbone").trainable is False
    assert len(model.trainable_weights) == 2  # Dense kernel + bias only
    out = model(tf.random.uniform((2, 96, 96, 3)))  # inputs are [0, 1]
    assert out.shape == (2, NUM_CLASSES) and np.isfinite(out.numpy()).all()


def test_mobilenet_input_is_mapped_to_minus1_1():
    model = build_transfer("mobilenetv2", size=96, weights=None)
    rescale = next(l for l in model.layers if isinstance(l, layers.Rescaling))
    np.testing.assert_allclose(rescale(tf.constant([0.0, 1.0])), [-1.0, 1.0])


def test_build_transfer_rejects_unknown_backbone():
    with pytest.raises(ValueError):
        build_transfer("vgg16", size=96, weights=None)


def test_unfreeze_top_skips_batchnorm():
    model = build_transfer("mobilenetv2", size=96, weights=None)
    frozen = len(model.trainable_weights)
    unfreeze_top(model, n=15)
    base = model.get_layer("backbone")
    trainable = [l for l in base.layers if l.trainable]
    assert trainable and not any(isinstance(l, layers.BatchNormalization) for l in trainable)
    assert all(l in base.layers[-15:] for l in trainable)
    assert len(model.trainable_weights) > frozen


def test_unfrozen_transfer_model_trains_one_step():
    model = build_transfer("mobilenetv2", size=96, weights=None)
    unfreeze_top(model, n=15)
    x = np.random.rand(8, 96, 96, 3).astype("float32")
    y = tf.one_hot(np.random.randint(0, NUM_CLASSES, 8), NUM_CLASSES)
    model.compile(keras.optimizers.Adam(1e-5), keras.losses.CategoricalCrossentropy(from_logits=True))
    assert np.isfinite(model.fit(x, y, batch_size=4, epochs=1, verbose=0).history["loss"][0])


# ----------------------------------------------------------------------
#                               registry
# ----------------------------------------------------------------------

def test_get_model_registry():
    assert get_model("baseline", widths=(8, 16)).name == "baseline_cnn"
    assert get_model("custom", act="swish", widths=(8, 16)).name == "custom_net"
    assert get_model("transfer", size=96, weights=None).name == "transfer_mobilenetv2"
    with pytest.raises(ValueError):
        get_model("resnet")