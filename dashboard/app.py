"""Simple Streamlit dashboard for the image classifier."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import classify_image

st.set_page_config(page_title="Image Classifier", page_icon="🖼️")

st.title("Image Classifier Dashboard")
st.write("Upload a single image to get the top predictions from the trained model.")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"])
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (OSError, ValueError):
        st.error("Please upload a valid image file.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)

    try:
        result = classify_image(image)
    except ValueError:
        st.error("The uploaded image could not be processed. Please try a different image.")
        st.stop()

    st.subheader("Prediction")
    st.metric(label="Predicted class", value=result["prediction"])
    st.metric(label="Confidence", value=f"{result['confidence']:.3%}")
    st.write("Top 3 predictions:")
    st.json(result["top3"])
