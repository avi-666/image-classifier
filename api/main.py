"""FastAPI prediction service for the image classifier."""
import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_PATH = Path("models/best_model.keras")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = (224, 224)

app = FastAPI(title="Image Classifier API")

# Model file maujood ho to load karo, warna dummy mode mein chalao
model = None
if MODEL_PATH.exists():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "Image Classifier API is running",
            "model_loaded": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image")

    image = image.resize(IMG_SIZE)
    batch = np.expand_dims(np.array(image), 0)

    if model is not None:
        probs = model.predict(batch)[0]
    else:
        probs = np.random.dirichlet(np.ones(len(CLASSES)))  # dummy output

    top3 = np.argsort(probs)[::-1][:3]
    return {
        "prediction": CLASSES[int(top3[0])],
        "confidence": float(probs[top3[0]]),
        "top3": [{"class": CLASSES[int(i)], "confidence": float(probs[i])} for i in top3],
        "dummy_mode": model is None,
    }