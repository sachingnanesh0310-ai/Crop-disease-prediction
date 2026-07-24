"""
utils/heuristic_analysis.py

Lightweight, non-ML "is this leaf healthy or affected?" check based on
color analysis. This exists as a stand-in for the trained CNN while
Phase 2 (model training) is still pending -- it gives an immediate,
useful answer without needing a dataset or trained weights.

How it works (simple, explainable, good enough for a preliminary check):
  1. Convert the image to HSV.
  2. Build a mask for "leaf-colored" pixels (green + yellow-green +
     brown/black spot tones) to separate the leaf from background.
  3. Within that leaf region, measure what fraction of pixels fall in
     "unhealthy" color ranges (brown, yellow, dark/necrotic spots)
     versus healthy green.
  4. If the unhealthy fraction crosses a threshold, flag the leaf as
     showing possible disease symptoms.

This is NOT a replacement for the trained CNN in train.py/predict.py
-- it can't name the specific disease, only flag that something looks
off. Once models/crop_model.keras exists, app.py uses the real model
instead of this fallback.
"""

import cv2
import numpy as np

# Fraction of the detected leaf area that must look "unhealthy" before
# we flag the leaf as possibly affected. Tuned conservatively to avoid
# over-flagging leaves with normal color variation.
AFFECTED_THRESHOLD = 0.10


def _leaf_and_symptom_masks(hsv_img):
    """Return (leaf_mask, symptom_mask) as boolean arrays."""
    # Healthy green range (broad, covers light-to-dark green leaves)
    healthy_lower = np.array([25, 30, 30])
    healthy_upper = np.array([95, 255, 255])
    healthy_mask = cv2.inRange(hsv_img, healthy_lower, healthy_upper)

    # Yellow / chlorosis range
    yellow_lower = np.array([15, 40, 60])
    yellow_upper = np.array([30, 255, 255])
    yellow_mask = cv2.inRange(hsv_img, yellow_lower, yellow_upper)

    # Brown / necrotic spot range (low saturation-ish browns, low value)
    brown_lower = np.array([0, 40, 20])
    brown_upper = np.array([20, 255, 180])
    brown_mask = cv2.inRange(hsv_img, brown_lower, brown_upper)

    # Very dark spots (blight / necrosis) -- low value regardless of hue
    dark_lower = np.array([0, 0, 0])
    dark_upper = np.array([180, 255, 40])
    dark_mask = cv2.inRange(hsv_img, dark_lower, dark_upper)

    symptom_mask = cv2.bitwise_or(yellow_mask, brown_mask)
    symptom_mask = cv2.bitwise_or(symptom_mask, dark_mask)

    leaf_mask = cv2.bitwise_or(healthy_mask, symptom_mask)

    return leaf_mask, symptom_mask


def analyze_leaf_health(image_path: str) -> dict:
    """
    Run the heuristic check on an image file.

    Returns a dict:
        {
            "leaf_detected": bool,
            "is_healthy": bool | None,   # None if no leaf detected
            "affected_percentage": float,
            "verdict": str,
            "note": str,
        }
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at '{image_path}'.")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Clean up noise a little before measuring
    hsv = cv2.GaussianBlur(hsv, (5, 5), 0)

    leaf_mask, symptom_mask = _leaf_and_symptom_masks(hsv)

    leaf_pixel_count = int(np.count_nonzero(leaf_mask))
    total_pixels = leaf_mask.size
    leaf_area_ratio = leaf_pixel_count / total_pixels

    # If barely any leaf-colored area was found, this probably isn't
    # a usable leaf photo (wrong subject, too zoomed out, bad lighting).
    if leaf_area_ratio < 0.05:
        return {
            "leaf_detected": False,
            "is_healthy": None,
            "affected_percentage": 0.0,
            "verdict": "No clear leaf detected",
            "note": (
                "Couldn't find enough leaf-colored area in this image. "
                "Try a closer, well-lit photo of a single leaf against a "
                "plain background."
            ),
        }

    symptom_pixel_count = int(np.count_nonzero(symptom_mask))
    affected_ratio = symptom_pixel_count / leaf_pixel_count if leaf_pixel_count else 0.0
    affected_percentage = round(affected_ratio * 100, 1)

    is_healthy = affected_ratio < AFFECTED_THRESHOLD

    if is_healthy:
        verdict = "Leaf appears healthy"
        note = (
            "No significant discoloration or spotting detected. This is a "
            "quick color-based check, not a diagnosis -- keep monitoring the plant."
        )
    else:
        verdict = "Possible disease symptoms detected"
        note = (
            "Discoloration, spotting, or browning was detected on a notable "
            "portion of the leaf. This heuristic can't identify the specific "
            "disease -- that requires the trained CNN model (see train.py)."
        )

    return {
        "leaf_detected": True,
        "is_healthy": is_healthy,
        "affected_percentage": affected_percentage,
        "verdict": verdict,
        "note": note,
    }
