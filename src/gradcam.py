"""Grad-CAM (Gradient-weighted Class Activation Mapping) for MobileNetV2."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import cm
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_class_names, load_model

IMG_SIZE = (224, 224)


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: Any,
    pred_index: int | None = None,
) -> tuple[np.ndarray, int]:
    """Calculate the Grad-CAM heatmap for a given input image."""
    import tensorflow as tf

    base_model = model.get_layer("mobilenetv2_1.00_224")
    last_conv_layer = base_model.get_layer("out_relu")

    intermediate_base = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[last_conv_layer.output, base_model.output],
    )

    rescaling = model.get_layer("rescaling_1")
    gap = model.get_layer("global_average_pooling2d_1")
    dropout = model.get_layer("dropout_1")
    dense = model.get_layer("dense_2")

    with tf.GradientTape() as tape:
        rescaled = rescaling(img_array)
        conv_outputs, base_features = intermediate_base(rescaled)
        tape.watch(conv_outputs)
        x = gap(base_features)
        x = dropout(x, training=False)
        preds = dense(x)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy(), int(pred_index)


def overlay_gradcam(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap_name: str = "jet",
) -> Image.Image:
    """Superimpose the Grad-CAM heatmap onto the original PIL image."""
    heatmap = np.uint8(255 * heatmap)
    try:
        import matplotlib

        jet = matplotlib.colormaps[colormap_name]
    except (AttributeError, KeyError):
        jet = cm.get_cmap(colormap_name)

    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = Image.fromarray(np.uint8(jet_heatmap * 255))
    jet_heatmap = jet_heatmap.resize(image.size, resample=Image.Resampling.BILINEAR)

    jet_heatmap_arr = np.array(jet_heatmap)
    orig_arr = np.array(image.convert("RGB"))

    superimposed = np.uint8(jet_heatmap_arr * alpha + orig_arr * (1.0 - alpha))
    return Image.fromarray(superimposed)


def explain_prediction(
    image: str | Path | Image.Image,
    model: Any | None = None,
) -> tuple[str, float, Image.Image]:
    """Generate prediction label, confidence, and Grad-CAM overlaid image."""
    model = model or load_model()
    if model is None:
        raise RuntimeError("Model could not be loaded for Grad-CAM explanation.")

    class_names = load_class_names()
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            orig = im.convert("RGB")
    elif isinstance(image, Image.Image):
        orig = image.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    resized = orig.resize(IMG_SIZE)
    img_arr = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)

    heatmap, pred_idx = make_gradcam_heatmap(img_arr, model)
    preds = model.predict(img_arr, verbose=0)[0]
    confidence = float(preds[pred_idx])
    pred_label = class_names[pred_idx]

    overlay = overlay_gradcam(orig, heatmap)
    return pred_label, confidence, overlay


if __name__ == "__main__":
    sample_img = Image.new("RGB", IMG_SIZE, color=(200, 100, 50))
    print("Grad-CAM module compiled successfully!")
