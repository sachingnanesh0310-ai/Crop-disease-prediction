"""
config.py
Central configuration for the Crop Disease Prediction project.
Keeping all paths/hyperparameters in one place makes it easy to
change them later without hunting through every script.
"""

import os

# ---------------------------------------------------------------
# Base paths
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")
TEST_DIR = os.path.join(DATASET_DIR, "test")

RAW_DATASET_DIR = os.path.join(DATASET_DIR, "raw")  # unsplit PlantVillage-style download

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.keras")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.json")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")

UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")

# ---------------------------------------------------------------
# Image / training hyperparameters
# ---------------------------------------------------------------
IMG_SIZE = (224, 224)          # matches MobileNetV2 / EfficientNetB0 input
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.15        # used only if splitting from RAW_DATASET_DIR
TEST_SPLIT = 0.15

# Transfer learning backbone: "mobilenet" or "efficientnet"
BACKBONE = "mobilenet"

RANDOM_SEED = 42

# Allowed upload extensions for the Flask app
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_SIZE_MB = 5
