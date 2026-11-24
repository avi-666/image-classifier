"""FastAPI prediction service for the image classifier."""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
from PIL import Image, UnidentifiedImageError  # pyright: ignore[reportMissingImports]

from src.predict import classify_image, load_class_names  # pyright: ignore[reportUnknownVariableType]

MODEL_PATH = ROOT / "models" / "best_model.keras"
CLASSES = load_class_names()
IMG_SIZE = (224, 224)

app = FastAPI(title="Image Classifier API")

model: Any | None = None
if MODEL_PATH.exists():
    try:
        import tensorflow as tf  # pyright: ignore[reportMissingModuleSource]
    except ImportError:
        tf = None

    if tf is not None:
        try:
            model = cast(
                Any,
                tf.keras.models.load_model(MODEL_PATH),  # pyright: ignore[reportUnknownMemberType]
            )
        except (OSError, ValueError, TypeError):
            model = None


@app.get("/")
def home() -> dict[str, Any]:
    return {
        "message": "Image Classifier API is running",
        "model_loaded": model is not None,
        "classes": CLASSES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Could not read the image") from None

    try:
        result = cast(dict[str, Any], classify_image(image, model=model))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    return {
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "top3": result["top3"],
        "dummy_mode": result["dummy_mode"],
    }


@app.post("/explain")
async def explain(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Could not read the image") from None

    try:
        from src.gradcam import explain_prediction

        pred_label, conf, overlay_img = explain_prediction(image, model=model)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {
            "prediction": pred_label,
            "confidence": conf,
            "heatmap_base64": b64_str,
        }
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        raise HTTPException(
            status_code=500, detail=f"Grad-CAM explanation failed: {exc}"
        ) from None
