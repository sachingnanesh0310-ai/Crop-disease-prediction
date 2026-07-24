"""
evaluate.py

Phase 5 (Testing) script -- run once a trained model exists at
MODEL_PATH. Reports accuracy, precision, recall, F1-score, and
plots a confusion matrix on the held-out test set.

Usage:
    python evaluate.py
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import TEST_DIR, MODEL_PATH, CLASS_INDICES_PATH, IMG_SIZE, BATCH_SIZE, MODEL_DIR


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"No trained model found at {MODEL_PATH}. Run train.py first.")
        return

    with open(CLASS_INDICES_PATH) as f:
        class_indices = json.load(f)
    class_names = [c for c, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False,
    )

    model = load_model(MODEL_PATH)

    print("Running predictions on test set...")
    y_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    out_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(out_path)
    print(f"\nConfusion matrix saved to {out_path}")


if __name__ == "__main__":
    main()
