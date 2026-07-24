"""
predict.py

Command-line prediction utility -- useful for quick testing without
spinning up the Flask app.

Usage:
    python predict.py path/to/leaf_image.jpg
"""

import json
import sys
import os

import numpy as np
from tensorflow.keras.models import load_model

from config import MODEL_PATH, CLASS_INDICES_PATH
from utils.preprocessing import preprocess_for_model
from disease_info import get_disease_info


def load_class_names():
    with open(CLASS_INDICES_PATH) as f:
        class_indices = json.load(f)
    # class_indices.json maps class_name -> index; invert it
    return {v: k for k, v in class_indices.items()}


def predict_image(image_path: str):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. Train the model first with train.py."
        )

    model = load_model(MODEL_PATH)
    index_to_class = load_class_names()

    batch = preprocess_for_model(image_path)
    predictions = model.predict(batch)[0]

    top_idx = int(np.argmax(predictions))
    class_name = index_to_class[top_idx]
    confidence = float(predictions[top_idx]) * 100

    info = get_disease_info(class_name)

    return {
        "class_name": class_name,
        "confidence": round(confidence, 2),
        "info": info,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    result = predict_image(sys.argv[1])
    print(json.dumps(result, indent=2))
