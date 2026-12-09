"""
Data Preparation & Reproducibility Pipeline
File: src/data_preparation.py
Target Dataset: FER-2013 Facial Expression Images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

#reproducibility seed initialization
def set_seed(seed=42):
    """Sets system-wide seeds for reproducibility and forces deterministic execution."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    #deterministic operations
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    print(f"--- Global random seed set to: {seed} ---")

#class distribution printer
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

#preprocessing function
def preprocess_image(image, label, transfer_learning=False):
    """
    Normalizes images to [0, 1] range and applies per-image standardization.
    Optionally morphs and resizes the image tensor structure for downstream Transfer Learning models.
    """
    #scaling normalization to [0, 1]
    image = tf.cast(image, tf.float32) / 255.0
    
    #standardize
    image = tf.image.per_image_standardization(image)
    
    #dynamic adjustment path for Transfer Models
    if transfer_learning:
        #convert grayscale to RGB
        image = tf.image.grayscale_to_rgb(image)
        #upscale frame resolution
        image = tf.image.resize(image, [224, 224])
        
    return image, label

#pipeline builder
def build_pipelines(batch_size=64, img_size=(48, 48), seed=42, use_transfer_learning=False):
    """
    Builds optimized tf.data.Dataset pipelines for training and testing.
    
    Returns:
        baseline_train_ds, augmented_train_ds, test_ds, class_names
    """
    # Initialize seeds
    set_seed(seed)
    
    # Relative paths mapping up from the 'src' subfolder
    train_dir = os.path.join("..", "data", "train")
    test_dir  = os.path.join("..", "data", "test")
    
    #display distributions
    print_class_distributions(train_dir, "train")
    print_class_distributions(test_dir, "test")
    
    AUTOTUNE = tf.data.AUTOTUNE


    
    #load datasets from directories
    raw_train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='categorical',
        color_mode='grayscale',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True,
        seed=seed
    )

    raw_test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels='inferred',
        label_mode='categorical',
        color_mode='grayscale',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False
    )
    
    class_names = raw_train_ds.class_names


    
    #augmentation layers for training dataset
    data_augmentation_layers = tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.15, seed=seed),
        layers.RandomZoom(0.15, seed=seed),
        layers.RandomContrast(0.15, seed=seed)
    ])
    
    def apply_train_augmentation(image, label):
        return data_augmentation_layers(image, training=True), label



    #BASELINE DATASETS
    baseline_train_ds = raw_train_ds.map(
        lambda x, y: preprocess_image(x, y, transfer_learning=use_transfer_learning), 
        num_parallel_calls=AUTOTUNE
    ).cache().shuffle(buffer_size=1000, seed=seed).prefetch(buffer_size=AUTOTUNE)

    #AUGMENTED TRAINING DATASET
    augmented_train_ds = raw_train_ds.map(
        lambda x, y: preprocess_image(x, y, transfer_learning=use_transfer_learning), 
        num_parallel_calls=AUTOTUNE
    ).map(
        apply_train_augmentation, 
        num_parallel_calls=AUTOTUNE
    ).cache().shuffle(buffer_size=1000, seed=seed).prefetch(buffer_size=AUTOTUNE)

    #CLEAN TESTING DATASET
    test_ds = raw_test_ds.map(
        lambda x, y: preprocess_image(x, y, transfer_learning=use_transfer_learning), 
        num_parallel_calls=AUTOTUNE
    ).cache().prefetch(buffer_size=AUTOTUNE)
    
    print("\n--- All tf.data Processing Pipelines Completed Successfully ---")
    return baseline_train_ds, augmented_train_ds, test_ds, class_names

# Allow running file standalone to verify setup paths work
if __name__ == "__main__":
    build_pipelines()

