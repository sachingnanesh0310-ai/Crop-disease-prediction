"""
train.py

Phase 2 (Model) script -- builds and trains a transfer-learning CNN
on the prepared dataset (dataset/train, dataset/validation).

NOTE (30% progress checkpoint): this script is complete and ready to
run, but has NOT been executed yet -- that depends on the dataset
being downloaded and split first (see prepare_dataset.py). Training,
evaluation, and saving the final model are part of the remaining work.

Usage:
    python train.py
"""

import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from config import (
    TRAIN_DIR, VAL_DIR, MODEL_DIR, MODEL_PATH, CLASS_INDICES_PATH,
    HISTORY_PATH, IMG_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE, BACKBONE,
)


def build_data_generators():
    """Augment training data; only rescale validation data."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical",
    )
    val_gen = val_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical",
    )
    return train_gen, val_gen


def build_model(num_classes: int, backbone: str = BACKBONE):
    """Transfer-learning classifier head on top of a frozen backbone."""
    input_shape = IMG_SIZE + (3,)

    if backbone == "efficientnet":
        base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    else:
        base = MobileNetV2(include_top=False, weights="imagenet", input_shape=input_shape)

    base.trainable = False  # freeze for initial training; unfreeze later for fine-tuning

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_gen, val_gen = build_data_generators()
    num_classes = train_gen.num_classes
    print(f"Detected {num_classes} classes: {list(train_gen.class_indices.keys())}")

    # Save class index mapping so predict.py / app.py can decode outputs later
    with open(CLASS_INDICES_PATH, "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy", mode="max"),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    with open(HISTORY_PATH, "w") as f:
        json.dump(history.history, f, indent=2)

    print(f"\nTraining complete. Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
