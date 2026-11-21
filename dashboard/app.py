
"""Streamlit dashboard connected to the Image Classifier API."""
import io

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Image Classifier", page_icon="🖼️")

st.title("Image Classifier Dashboard")
st.write("Upload an image to get predictions from the trained model.")

uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "bmp", "webp"]
)

if uploaded is not None:
    image_bytes = uploaded.getvalue()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, ValueError):
        st.error("Please upload a valid image file.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Getting prediction from API..."):
        try:
            response = httpx.post(
                API_URL,
                files={
                    "file": (
                        uploaded.name,
                        image_bytes,
                        uploaded.type or "application/octet-stream"
                    )
                },
                timeout=60.0
            )
            response.raise_for_status()
            result = response.json()

        except httpx.HTTPStatusError as exc:
            st.error(f"API error: {exc.response.text}")
            st.stop()

        except httpx.RequestError:
            st.error(
                "Could not connect to API. "
                "Please make sure FastAPI server is running."
            )
            st.stop()

    st.subheader("Prediction")

    st.metric(
        label="Predicted class",
        value=result["prediction"]
    )

    st.metric(
        label="Confidence",
        value=f"{result['confidence']:.3%}"
    )

    st.write("Top 3 predictions:")

    top3 = result["top3"]

    chart_data = {
        "Class": [item["class"] for item in top3],
        "Confidence (%)": [
            item["confidence"] * 100 for item in top3
        ]
    }

    df = pd.DataFrame(chart_data)

    st.bar_chart(
        df,
        x="Class",
        y="Confidence (%)"
    )
