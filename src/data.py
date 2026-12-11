"""
Data Preparation & Reproducibility Pipeline
File: src/data_preparation.py
Target Dataset: FER-2013 Facial Expression Images
"""

import os
 
import tensorflow as tf
from tensorflow.keras import layers
 
 
def set_seed(seed=42):
    """Seeds Python/NumPy/TensorFlow and turns on deterministic ops."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    print(f"--- Global random seed set to: {seed} ---")
 
 
def print_class_distributions(directory_path, split_name):
    """Parses and prints per-class directory sample counts."""
    print(f"\n--- Class Distribution for {split_name.upper()} ---")
    if not os.path.exists(directory_path):
        print(f"Error: Directory {directory_path} does not exist.")
        return
 
    total_images = 0
    for category in sorted(os.listdir(directory_path)):
        category_path = os.path.join(directory_path, category)
        if os.path.isdir(category_path):
            count = len(os.listdir(category_path))
            total_images += count
            print(f"  * {category}: {count} images")
    print(f"Total {split_name} images: {total_images}")
 
 
def build_pipelines(batch_size=64, img_size=(48, 48), seed=42, use_transfer_learning=False,
                    val_split=0.1, data_root=os.path.join("..", "data")):
    """
    Returns:
        baseline_train_ds, augmented_train_ds, val_ds, test_ds, class_names
 
    The validation set is carved out of the training folder, so the test set is only used
    for the final report (checkpoint selection in train.py uses the validation set).
    """
    set_seed(seed)
 
    train_dir = os.path.join(data_root, "train")
    test_dir = os.path.join(data_root, "test")
    print_class_distributions(train_dir, "train")
    print_class_distributions(test_dir, "test")
 
    AUTOTUNE = tf.data.AUTOTUNE
 
    # Unbatched (batch_size=None) so we can shuffle individual samples, then batch ourselves.
    # IMPORTANT: train and validation must be loaded with the SAME seed, validation_split AND shuffle=True;
    # the file list is shuffled inside image_dataset_from_directory before it is split, so a different
    # shuffle setting would make the two subsets overlap.
    def load(directory, **kw):
        return tf.keras.utils.image_dataset_from_directory(
            directory, labels="inferred", label_mode="categorical", color_mode="grayscale",
            batch_size=None, image_size=img_size, **kw)
 
    raw_train = load(train_dir, validation_split=val_split, subset="training", seed=seed, shuffle=True)
    raw_val = load(train_dir, validation_split=val_split, subset="validation", seed=seed, shuffle=True)
    raw_test = load(test_dir, shuffle=False)
    class_names = raw_train.class_names
 
    def scale(x, y):
        return tf.cast(x, tf.float32) / 255.0, y
 
    def to_backbone_size(x, y):
        x = tf.image.grayscale_to_rgb(x)
        return tf.image.resize(x, [224, 224]), y
 
    augmenter = tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.15, seed=seed),
        layers.RandomZoom(0.15, seed=seed),
        layers.RandomContrast(0.15, seed=seed),
    ])
 
    def augment(x, y):
        x = augmenter(x, training=True)
        return tf.clip_by_value(x, 0.0, 1.0), y  # keep the [0, 1] contract
 
    # Cache the small 48x48 grayscale tensors only. Caching 224x224x3 float32 would need ~17 GB for train.
    # Augmentation and resizing come AFTER the cache, so each epoch sees fresh random augmentations.
    train_cached = raw_train.map(scale, num_parallel_calls=AUTOTUNE).cache()
 
    def finish(ds):
        if use_transfer_learning:
            ds = ds.map(to_backbone_size, num_parallel_calls=AUTOTUNE)
        return ds.prefetch(AUTOTUNE)
 
    def train_pipeline(augmented):
        ds = train_cached.shuffle(30_000, seed=seed, reshuffle_each_iteration=True).batch(batch_size)
        if augmented:
            ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
        return finish(ds)
 
    def eval_pipeline(raw):
        return finish(raw.map(scale, num_parallel_calls=AUTOTUNE).cache().batch(batch_size))
 
    baseline_train_ds = train_pipeline(augmented=False)
    augmented_train_ds = train_pipeline(augmented=True)
    val_ds = eval_pipeline(raw_val)
    test_ds = eval_pipeline(raw_test)
 
    print("\n--- All tf.data Processing Pipelines Completed Successfully ---")
    return baseline_train_ds, augmented_train_ds, val_ds, test_ds, class_names
 
 
if __name__ == "__main__":
    build_pipelines()