"""FastAPI prediction service for the image classifier."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
from PIL import Image, UnidentifiedImageError  # pyright: ignore[reportMissingImports]

from src.predict import classify_image

MODEL_PATH = ROOT / "models" / "best_model.keras"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = (224, 224)

app = FastAPI(title="Image Classifier API")

MODEL = None
if MODEL_PATH.exists():
    try:
        import tensorflow as tf  # pyright: ignore[reportMissingModuleSource]
    except ImportError:
        tf = None

    if tf is not None:
        try:
            MODEL = tf.keras.models.load_model(MODEL_PATH)
        except (OSError, ValueError, TypeError):
            MODEL = None


@app.get("/")
def home():
    return {
        "message": "Image Classifier API is running",
        "model_loaded": MODEL is not None,
        "classes": CLASSES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Could not read the image") from None

    result = classify_image(image, model=MODEL)
    return {
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "top3": result["top3"],
        "dummy_mode": result["dummy_mode"],
    }
