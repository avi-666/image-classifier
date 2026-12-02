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

# Upload limits
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB
MAX_IMAGE_PIXELS = 50_000_000
UPLOAD_ERROR = "Please upload a valid image under 10MB"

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

    try:
        from src.universal import warmup_detectors

        warmup_detectors()
    except (OSError, ValueError, RuntimeError, TypeError):
        pass


async def read_valid_image(file: UploadFile) -> Image.Image:
    """Read an upload safely: it must be an image, under 10MB, and readable."""
    if (
        file.content_type
        and file.content_type != "application/octet-stream"
        and not file.content_type.startswith("image/")
    ):
        raise HTTPException(status_code=400, detail=UPLOAD_ERROR)

    # Read at most 10MB + 1 byte, so a huge file never fills the memory.
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=UPLOAD_ERROR)

    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail=UPLOAD_ERROR)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail=UPLOAD_ERROR) from None


@app.get("/")
def home() -> dict[str, Any]:
    return {
        "message": "Image Classifier API is running",
        "model_loaded": model is not None,
        "classes": CLASSES,
    }


@app.post("/predict")
@app.post("/identify")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    image = await read_valid_image(file)

    try:
        from src.universal import universal_classify

        u_res = universal_classify(image)
        return {
            "prediction": u_res["object_name"],
            "confidence": u_res["confidence"],
            "domain": u_res["domain"],
            "icon": u_res["icon"],
            "target_bin": u_res["target_bin"],
            "bin_color": u_res["bin_color"],
            "bin_bg": u_res["bin_bg"],
            "action": u_res["action"],
            "fact": u_res["fact"],
            "top_alternatives": u_res["top_alternatives"],
            "detected_objects": u_res["detected_objects"],
            "waste_info": u_res["waste_info"],
            "top3": [
                {"class": u_res["object_name"], "confidence": u_res["confidence"]}
            ]
            + [
                {"class": alt["name"], "confidence": alt["confidence"]}
                for alt in u_res["top_alternatives"][:2]
            ],
            "dummy_mode": False,
        }
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        try:
            res = cast(dict[str, Any], classify_image(image, model=model))
            return {
                "prediction": res["prediction"],
                "confidence": res["confidence"],
                "domain": "Physical Object",
                "icon": "📦",
                "target_bin": "Standard Recycling Bin",
                "bin_color": "#2563eb",
                "bin_bg": "#dbeafe",
                "action": "Follow municipal disposal guidance.",
                "fact": "Sorting recyclables properly helps the environment.",
                "top_alternatives": [],
                "waste_info": {},
                "top3": res["top3"],
                "dummy_mode": res.get("dummy_mode", False),
            }
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from None
        except (OSError, RuntimeError, TypeError):
            raise HTTPException(status_code=500, detail=str(exc)) from None


@app.post("/explain")
async def explain(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    image = await read_valid_image(file)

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