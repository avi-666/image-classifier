"""Utilities for loading and running the image classifier model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "best_model.keras"
DEFAULT_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = (224, 224)


def load_class_names() -> list[str]:
    """Class order saved with the trained model."""
    results_path = ROOT / "models" / "results.json"
    if results_path.exists():
        try:
            names = json.loads(results_path.read_text(encoding="utf-8")).get("class_names")
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            names = None
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return list(DEFAULT_CLASSES)


def load_model(model_path: str | Path | None = None):
    """Load the saved TensorFlow model from disk if TensorFlow is available."""
    model_file = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not model_file.is_absolute():
        model_file = ROOT / model_file

    if not model_file.exists():
        return None

    try:
        import tensorflow as tf  # pyright: ignore[reportMissingModuleSource]
    except ImportError:
        return None

    try:
        return tf.keras.models.load_model(model_file)
    except (OSError, ValueError, TypeError):
        return None


def _to_rgb(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        if np.issubdtype(array.dtype, np.floating) and float(np.nanmax(array)) <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    return image.convert("RGB")


def _preprocess_image(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Resize to the training size and keep pixels in 0-255.

    best_model.keras already applies its own rescaling layer.
    """
    resized = _to_rgb(image).resize(IMG_SIZE)
    return np.asarray(resized, dtype=np.float32)


def classify_image(image: Image.Image | np.ndarray | str | Path, model=None):
    """Predict class probabilities for a single image."""
    class_names = load_class_names()
    model = model or load_model()
    batch = np.expand_dims(_preprocess_image(image), axis=0)

    if model is not None:
        probs = np.asarray(model.predict(batch, verbose=0), dtype=np.float32).reshape(-1)
        dummy_mode = False
    else:
        probs = np.full(len(class_names), 1.0 / len(class_names), dtype=np.float32)
        dummy_mode = True

    if len(probs) != len(class_names):
        class_names = [f"class_{i}" for i in range(len(probs))]

    top3 = np.argsort(probs)[::-1][:3]
    return {
        "prediction": class_names[int(top3[0])],
        "confidence": float(probs[top3[0]]),
        "top3": [
            {"class": class_names[int(i)], "confidence": float(probs[i])}
            for i in top3
        ],
        "dummy_mode": dummy_mode,
        "class_probabilities": {
            class_name: float(prob) for class_name, prob in zip(class_names, probs)
        },
    }


if __name__ == "__main__":
    sample = Image.new("RGB", IMG_SIZE, color=(255, 0, 0))
    print(classify_image(sample))
