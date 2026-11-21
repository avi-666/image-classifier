
"""Professional Streamlit dashboard for the Image Classifier."""
import io

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Image Classifier",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Image Classification System")
st.write(
    "Upload an image and let the trained AI model "
    "identify its category."
)

st.divider()

uploaded = st.file_uploader(
    "Upload your image",
    type=["png", "jpg", "jpeg", "bmp", "webp"]
)

if uploaded is not None:
    image_bytes = uploaded.getvalue()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, ValueError):
        st.error("Please upload a valid image file.")
        st.stop()

    left, right = st.columns(2)

    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with right:
        st.subheader("Prediction Results")

        with st.spinner("AI model is analyzing your image..."):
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
                    "Please make sure FastAPI is running."
                )
                st.stop()

        st.success("Prediction completed successfully!")

        st.metric(
            "Predicted Category",
            result["prediction"].title()
        )

        st.metric(
            "Model Confidence",
            f"{result['confidence']:.2%}"
        )

        st.caption(
            "Actual trained model"
            if not result["dummy_mode"]
            else "Demo prediction mode"
        )

    st.divider()

    st.subheader("Top 3 Predictions")

    top3 = result["top3"]

    chart_data = pd.DataFrame({
        "Class": [item["class"].title() for item in top3],
        "Confidence (%)": [
            item["confidence"] * 100 for item in top3
        ]
    })

    st.bar_chart(
        chart_data,
        x="Class",
        y="Confidence (%)"
    )

else:
    st.info("Please upload an image to start classification.")

st.divider()

st.caption(
    "Image Classification System | Powered by TensorFlow, "
    "FastAPI and Streamlit"
)
