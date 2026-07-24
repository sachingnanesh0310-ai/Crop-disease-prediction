# AI-Powered Crop Disease Prediction System

A machine learning web application that predicts crop diseases from leaf
images and recommends treatment/prevention steps.

## Current Status: ~30% Complete

This repo represents the end-to-end **scaffolding** of the project:
project structure, dataset pipeline, model architecture, Flask backend,
and frontend are all written and wired together. What's **not** done
yet is running the actual training (Phase 2 onward), since that
requires the dataset to be downloaded first.

### Interim feature: heuristic leaf health check

Since the CNN isn't trained yet, uploading an image right now runs a
lightweight **OpenCV color-analysis check** (`utils/heuristic_analysis.py`)
instead of a hard "not available" message. It answers *"does this leaf
look healthy or affected?"* by measuring the proportion of
brown/yellow/dark discoloration versus healthy green in the leaf area.
It can't name the specific disease -- that needs the trained CNN.
Once `models/crop_model.keras` exists, `app.py` automatically switches
to full disease-name predictions and this fallback is skipped.

| Phase | Status |
|---|---|
| 0. Project setup & structure | ✅ Done |
| 1. Dataset acquisition & splitting | ⚙️ Script ready (`prepare_dataset.py`), dataset not yet downloaded |
| 2. Model training | ⚙️ Script ready (`train.py`), not yet run |
| 3. Backend (Flask) | ✅ Done, degrades gracefully until a trained model exists |
| 4. Frontend (upload + results UI) | ✅ Done |
| 5. Evaluation (metrics, confusion matrix) | ⚙️ Script ready (`evaluate.py`), pending trained model |
| 6. Documentation (report, PPT, demo) | ⏳ Not started |

## Project Structure

```
CropDiseasePrediction/
├── dataset/
│   ├── raw/            <- put downloaded PlantVillage classes here (not included)
│   ├── train/
│   ├── validation/
│   └── test/
├── models/              <- trained model + class index mapping get saved here
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── uploads/         <- user-uploaded images at inference time
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
├── utils/
│   └── preprocessing.py
├── app.py                <- Flask app entry point
├── config.py              <- central paths & hyperparameters
├── disease_info.py         <- disease descriptions / prevention / treatment
├── evaluate.py
├── predict.py
├── prepare_dataset.py
├── train.py
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Get the dataset

Download the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
(or another labeled leaf-disease dataset) and place each disease class
in its own folder under `dataset/raw/`, e.g.:

```
dataset/raw/Tomato___Early_blight/*.jpg
dataset/raw/Tomato___Late_blight/*.jpg
dataset/raw/Tomato___healthy/*.jpg
...
```

Then split it:

```bash
python prepare_dataset.py
```

### 2. Train the model

```bash
python train.py
```

This trains a MobileNetV2-based transfer learning model and saves the
best checkpoint to `models/crop_model.keras`.

### 3. Evaluate

```bash
python evaluate.py
```

Prints precision/recall/F1 per class and saves a confusion matrix
image to `models/confusion_matrix.png`.

### 4. Run the web app

```bash
python app.py
```

Visit `http://127.0.0.1:5000` and upload a leaf image. Until a
trained model exists at `models/crop_model.keras`, the app will
show a friendly notice instead of crashing.

## Remaining Work

- [ ] Download and organize the dataset
- [ ] Run training and tune hyperparameters
- [ ] Evaluate model, record accuracy/precision/recall/F1
- [ ] Fill out `disease_info.py` for every trained class
- [ ] Write the final project report and presentation
- [ ] Record a demo video
- [ ] Push to GitHub with a public README

## Tech Stack

- **ML/DL:** TensorFlow, Keras, MobileNetV2 (transfer learning)
- **Image processing:** OpenCV, Pillow, NumPy
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Evaluation:** scikit-learn, matplotlib, seaborn
