"""
prepare_dataset.py

Phase 1 (Dataset) helper script.

Takes a raw, class-per-folder dataset (e.g. PlantVillage downloaded from
Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease) sitting in
dataset/raw/<class_name>/*.jpg and splits it into:

    dataset/train/<class_name>/...
    dataset/validation/<class_name>/...
    dataset/test/<class_name>/...

Usage:
    1. Download the PlantVillage dataset and extract it so each disease
       class has its own folder inside dataset/raw/
    2. Run:  python prepare_dataset.py
"""

import os
import shutil
import random

from config import (
    RAW_DATASET_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR,
    VALIDATION_SPLIT, TEST_SPLIT, RANDOM_SEED,
)

random.seed(RANDOM_SEED)

VALID_EXTS = (".jpg", ".jpeg", ".png")


def list_classes(raw_dir):
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"Raw dataset folder not found at '{raw_dir}'.\n"
            "Download PlantVillage (or your dataset of choice), and place "
            "one folder per class inside dataset/raw/ before running this script."
        )
    return sorted(
        d for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d))
    )


def split_and_copy(class_name, files, src_dir):
    random.shuffle(files)
    n = len(files)
    n_test = int(n * TEST_SPLIT)
    n_val = int(n * VALIDATION_SPLIT)

    test_files = files[:n_test]
    val_files = files[n_test:n_test + n_val]
    train_files = files[n_test + n_val:]

    for split_name, split_files, split_root in (
        ("train", train_files, TRAIN_DIR),
        ("validation", val_files, VAL_DIR),
        ("test", test_files, TEST_DIR),
    ):
        dest_dir = os.path.join(split_root, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        for fname in split_files:
            shutil.copy2(os.path.join(src_dir, fname), os.path.join(dest_dir, fname))

    return len(train_files), len(val_files), len(test_files)


def main():
    classes = list_classes(RAW_DATASET_DIR)
    if not classes:
        print("No class folders found inside dataset/raw/. Nothing to do.")
        return

    print(f"Found {len(classes)} classes. Splitting into train/validation/test...\n")

    summary = []
    for class_name in classes:
        src_dir = os.path.join(RAW_DATASET_DIR, class_name)
        files = [f for f in os.listdir(src_dir) if f.lower().endswith(VALID_EXTS)]

        if not files:
            print(f"  [skip] '{class_name}' has no valid image files.")
            continue

        n_train, n_val, n_test = split_and_copy(class_name, files, src_dir)
        summary.append((class_name, n_train, n_val, n_test))
        print(f"  {class_name:35s} train={n_train:4d}  val={n_val:4d}  test={n_test:4d}")

    total_train = sum(s[1] for s in summary)
    total_val = sum(s[2] for s in summary)
    total_test = sum(s[3] for s in summary)

    print("\nDone.")
    print(f"Total images -> train: {total_train}, validation: {total_val}, test: {total_test}")


if __name__ == "__main__":
    main()
