"""
utils/preprocessing.py

Shared image preprocessing helpers used by both train.py (bulk, via
Keras ImageDataGenerator) and predict.py / app.py (single image at
inference time). Keeping this logic in one place guarantees training
and inference see images treated the same way.
"""

import numpy as np
import cv2
from PIL import Image

from config import IMG_SIZE


def load_image_cv2(image_path):
    """Read an image from disk with OpenCV, convert BGR -> RGB."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at '{image_path}'.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def resize_image(img, size=IMG_SIZE):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def normalize_image(img):
    """Scale pixel values to the [0, 1] range."""
    return img.astype("float32") / 255.0


def preprocess_for_model(image_path):
    """
    Full pipeline for a single image: load -> resize -> normalize ->
    add batch dimension. Returns an array shaped (1, H, W, 3), ready
    to be passed to model.predict().
    """
    img = load_image_cv2(image_path)
    img = resize_image(img)
    img = normalize_image(img)
    img = np.expand_dims(img, axis=0)
    return img


def is_probably_leaf_image(image_path, min_green_ratio=0.05):
    """
    Very lightweight sanity check (NOT a replacement for the model)
    that flags images unlikely to contain plant material, based on
    the proportion of green-ish pixels. Used to give the user an
    early warning in the UI before running inference.
    """
    img = load_image_cv2(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.count_nonzero(mask) / mask.size
    return green_ratio >= min_green_ratio


def validate_image_file(pil_image: Image.Image, max_dim=6000):
    """Basic guardrails on uploaded files before they hit the pipeline."""
    width, height = pil_image.size
    if width > max_dim or height > max_dim:
        raise ValueError("Image dimensions are too large.")
    if pil_image.mode not in ("RGB", "RGBA", "L"):
        raise ValueError("Unsupported image color mode.")
    return True
