"""Training runs for FER-2013. From src/:  python train.py baseline custom   |   python train.py all [--epochs N]"""
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from data import build_pipelines, set_seed
from metrics import FocalLossMulticlass, LabelSmoothingCrossEntropy, MacroF1, TopKAccuracy
from model import build_cnn, build_transfer, unfreeze_top

keras = tf.keras
SEED = 42

# ------------------------------------------------------------------ run configs
COMMON = {"batch_size": 64, "epochs": 40, "lr": 2e-3, "weight_decay": 1e-4, "loss": "ce",
          "act": "relu", "res_se": False, "augment": False, "transfer": False, "finetune": False,
          "weights": "imagenet"}

RUNS = {
    # the four required models (transfer_finetune needs transfer_frozen's checkpoint, so keep this order)
    "baseline":          {},
    "augmented":         {"augment": True},
    "transfer_frozen":   {"transfer": True, "augment": True, "epochs": 12},
    "transfer_finetune": {"transfer": True, "augment": True, "epochs": 12, "finetune": True, "lr": 1e-4},
    "custom":            {"act": "swish", "res_se": True, "augment": True},
    # ablations around "custom": activation, layers, loss
    "abl_act_relu":      {"act": "relu", "res_se": True, "augment": True},
    "abl_act_hswish":    {"act": "hard_swish", "res_se": True, "augment": True},
    "abl_layers_plain":  {"act": "swish", "res_se": False, "augment": True},
    "abl_loss_ls":       {"act": "swish", "res_se": True, "augment": True, "loss": "ls"},
    "abl_loss_focal":    {"act": "swish", "res_se": True, "augment": True, "loss": "focal"},
}


# ------------------------------------------------------------------ helpers
def pixel_stats(ds):
    """Mean/std of the (un-augmented) training pixels in [0, 1], for the Normalization layer."""
    n = s = s2 = 0.0
    for x, _ in ds:
        x = tf.cast(x, tf.float64)
        n += float(tf.size(x))
        s += float(tf.reduce_sum(x))
        s2 += float(tf.reduce_sum(tf.square(x)))
    mean = s / n
    return mean, float(np.sqrt(s2 / n - mean ** 2))


def predict_logits(model, ds):
    """Logits and integer labels from ONE pass, so they can never be misaligned."""
    logits, labels = [], []
    for x, y in ds:
        logits.append(model.predict_on_batch(x))
        labels.append(y.numpy().argmax(1))
    return np.concatenate(logits), np.concatenate(labels)


def score(logits, y, confusion=False):
    """Accuracy, macro-F1 and top-5 accuracy from logits (scikit-learn as the reference)."""
    pred = logits.argmax(1)
    out = {"accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, average="macro")),
           "top5": float((np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1).mean())}
    if confusion:
        out["confusion"] = confusion_matrix(y, pred, labels=range(logits.shape[1])).tolist()
    return out


def steps_per_epoch(ds):
    n = int(tf.data.experimental.cardinality(ds))
    return n if n > 0 else sum(1 for _ in ds)


# ------------------------------------------------------------------ training
def train(name, epochs=None):
    cfg = {**COMMON, **RUNS[name]}
    cfg["epochs"] = epochs or cfg["epochs"]

    baseline_ds, augmented_ds, val_ds, test_ds, class_names = build_pipelines(
        batch_size=cfg["batch_size"], seed=SEED, use_transfer_learning=cfg["transfer"])
    train_ds = augmented_ds if cfg["augment"] else baseline_ds
    set_seed(SEED)

    if cfg["finetune"]:
        model = keras.models.load_model("checkpoints/transfer_frozen.keras", compile=False)
        unfreeze_top(model)
    elif cfg["transfer"]:
        model = build_transfer(weights=cfg["weights"], num_classes=len(class_names))
    else:
        mean, std = pixel_stats(baseline_ds)
        print(f"train pixel mean={mean:.4f} std={std:.4f}")
        model = build_cnn(cfg["act"], cfg["res_se"], mean, std)

    loss = {"ce": keras.losses.CategoricalCrossentropy(from_logits=True),
            "ls": LabelSmoothingCrossEntropy(0.1),
            "focal": FocalLossMulticlass(gamma=2.0)}[cfg["loss"]]
    steps = steps_per_epoch(train_ds) * cfg["epochs"]
    lr = keras.optimizers.schedules.CosineDecay(cfg["lr"], decay_steps=steps, alpha=0.01)
    model.compile(keras.optimizers.AdamW(lr, weight_decay=cfg["weight_decay"]), loss,
                  metrics=[TopKAccuracy(1), TopKAccuracy(5), MacroF1()])
    print(f"{name}: {model.count_params():,} params")

    for d in ("checkpoints", "logs", "results/runs"):
        os.makedirs(d, exist_ok=True)
    ckpt = f"checkpoints/{name}.keras"
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], verbose=2, callbacks=[
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_macro_f1", mode="max", save_best_only=True),
        keras.callbacks.CSVLogger(f"logs/{name}.csv")])

    best = keras.models.load_model(ckpt, compile=False)
    val_logits, y_va = predict_logits(best, val_ds)
    test_logits, y_te = predict_logits(best, test_ds)
    res = {"run": name, "config": cfg, "classes": list(class_names), "params": best.count_params(),
           "train_min": (time.time() - t0) / 60,
           "best_epoch": int(np.argmax(hist.history["val_macro_f1"])) + 1,
           "val": score(val_logits, y_va),
           "test": score(test_logits, y_te, confusion=True)}
    with open(f"results/runs/{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"[{name}] val { {k: round(v, 4) for k, v in res['val'].items()} } | "
          f"test { {k: round(v, 4) for k, v in res['test'].items() if k != 'confusion'} }")


if __name__ == "__main__":
    args = sys.argv[1:]
    n_epochs = int(args[args.index("--epochs") + 1]) if "--epochs" in args else None
    names = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--epochs")]
    for run in (list(RUNS) if names == ["all"] else names):
        train(run, n_epochs)