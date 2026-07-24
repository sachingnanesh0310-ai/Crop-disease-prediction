"""
app.py

Phase 3 (Backend) -- Flask application serving the upload UI and
prediction endpoint.

NOTE (30% progress checkpoint): the full disease-name prediction
(specific class + confidence, via the trained CNN) is not available
until models/crop_model.keras exists -- i.e. until train.py has
actually been run. Until then, /predict falls back to a lightweight
OpenCV-based heuristic (utils/heuristic_analysis.py) that answers the
simpler "does this leaf look healthy or affected?" question using
color analysis, so the app is fully usable end-to-end today. Once the
CNN is trained, this route automatically switches to full predictions.

Usage:
    python app.py
"""

import os
import uuid

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image

from config import UPLOAD_DIR, ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB, MODEL_PATH
from utils.preprocessing import validate_image_file
from utils.heuristic_analysis import analyze_leaf_health

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024

os.makedirs(UPLOAD_DIR, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "leaf_image" not in request.files:
        flash("No file selected.")
        return redirect(url_for("index"))

    file = request.files["leaf_image"]

    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a JPG or PNG image.")
        return redirect(url_for("index"))

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    save_path = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)

    try:
        with Image.open(save_path) as img:
            validate_image_file(img)
    except Exception as exc:
        os.remove(save_path)
        flash(f"Invalid image: {exc}")
        return redirect(url_for("index"))

    image_url = url_for("static", filename=f"uploads/{filename}")

    if not os.path.exists(MODEL_PATH):
        # Trained CNN isn't available yet (Phase 2 still in progress).
        # Fall back to the lightweight heuristic check instead of just
        # bailing out, so the app still gives a useful answer today.
        try:
            heuristic = analyze_leaf_health(save_path)
        except Exception as exc:
            os.remove(save_path)
            flash(f"Couldn't analyze this image: {exc}")
            return redirect(url_for("index"))

        return render_template(
            "heuristic_result.html",
            image_path=image_url,
            result=heuristic,
        )

    # Imported lazily so the app can still start / serve the upload
    # page even before TensorFlow + a trained model are available.
    from predict import predict_image
    result = predict_image(save_path)

    return render_template(
        "result.html",
        image_path=image_url,
        class_name=result["class_name"],
        confidence=result["confidence"],
        info=result["info"],
    )


if __name__ == "__main__":
    app.run(debug=True)
