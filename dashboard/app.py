
"""Professional Streamlit dashboard for the Image Classifier with FastAPI integration."""

import io
import os

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

DEFAULT_API_URL = os.environ.get(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

st.set_page_config(
    page_title="Image Classifier",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ Image Classification System")

st.write(
    "Upload an image and let the trained AI model "
    "identify its category."
)

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

api_url = st.sidebar.text_input(
    "FastAPI Predict URL:",
    value=DEFAULT_API_URL,
    help="FastAPI endpoint URL for predictions.",
)

# Test API connectivity
try:
    health_url = api_url.rsplit("/predict", 1)[0] + "/"

    r = httpx.get(health_url, timeout=2.0)

    if r.status_code == 200 and r.json().get("model_loaded"):
        st.sidebar.success("🟢 API Connected & Model Loaded")
    else:
        st.sidebar.warning("🟡 API Responded (Check model status)")

except (httpx.HTTPError, OSError):
    st.sidebar.info(
        "ℹ️ Local/Remote API (Ensure FastAPI server is running)"
    )

st.divider()

uploaded = st.file_uploader(
    "Upload your image",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
)

if uploaded is not None:

    image_bytes = uploaded.getvalue()

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except (OSError, ValueError):
        st.error("Please upload a valid image file.")
        st.stop()

    left, right = st.columns(2)

    with left:
        st.subheader("Uploaded Image")
        st.image(image, width=350)

    with right:
        st.subheader("Prediction Results")

        with st.spinner("AI model is analyzing your image..."):

            try:
                response = httpx.post(
                    api_url,
                    files={
                        "file": (
                            uploaded.name,
                            image_bytes,
                            uploaded.type or "application/octet-stream",
                        )
                    },
                    timeout=60.0,
                )

                response.raise_for_status()
                result = response.json()

            except httpx.HTTPStatusError as exc:
                st.error(f"API error: {exc.response.text}")
                st.stop()

            except httpx.RequestError:
                st.error(
                    "Could not connect to API. "
                    "Please make sure FastAPI is running "
                    "(python -m uvicorn api.main:app)."
                )
                st.stop()

        st.success("Prediction completed successfully!")

        st.metric(
            "Predicted Category",
            result["prediction"].title(),
        )

        st.metric(
            "Model Confidence",
            f"{result['confidence']:.2%}",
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
        "Class": [
            item["class"].title() for item in top3
        ],
        "Confidence (%)": [
            round(item["confidence"] * 100, 2)
            for item in top3
        ],
    })

    chart_data = chart_data.sort_values(
        by="Confidence (%)",
        ascending=True,
    )

    st.bar_chart(
        chart_data,
        x="Confidence (%)",
        y="Class",
        horizontal=True,
        height=250,
    )

    st.caption(
        "The chart shows the confidence score "
        "of the top 3 predicted categories."
    )

    st.divider()

    # Vansh's Task: Explainable AI (Grad-CAM Heatmap Toggle)
    st.subheader("🔍 AI Model Explainability (Grad-CAM)")
    show_gradcam = st.toggle(
        "Show AI Focus Heatmap",
        value=False,
        help="Visual explanation showing which image regions the neural network focused on.",
    )

    if show_gradcam:
        with st.spinner("Generating AI visual attention heatmap..."):
            try:
                import base64

                explain_url = api_url.rsplit("/predict", 1)[0] + "/explain"
                exp_resp = httpx.post(
                    explain_url,
                    files={
                        "file": (
                            uploaded.name,
                            image_bytes,
                            uploaded.type or "application/octet-stream",
                        )
                    },
                    timeout=30.0,
                )
                if exp_resp.status_code == 200:
                    heatmap_data = exp_resp.json()
                    raw_b64 = heatmap_data.get("heatmap_base64", "")
                    if raw_b64:
                        heatmap_bytes = base64.b64decode(raw_b64)
                        heatmap_img = Image.open(io.BytesIO(heatmap_bytes))

                        col_orig, col_cam = st.columns(2)
                        with col_orig:
                            st.write("**Original Image**")
                            st.image(image, use_container_width=True)
                        with col_cam:
                            st.write("**AI Focus Heatmap Overlay**")
                            st.image(heatmap_img, use_container_width=True)

                        st.caption(
                            f"Warm highlighted areas (red/yellow) indicate visual patterns MobileNetV2 used to detect '{result['prediction'].title()}'."
                        )
                else:
                    from src.gradcam import explain_prediction

                    _, _, overlay_img = explain_prediction(image)
                    col_orig, col_cam = st.columns(2)
                    with col_orig:
                        st.write("**Original Image**")
                        st.image(image, use_container_width=True)
                    with col_cam:
                        st.write("**AI Focus Heatmap Overlay**")
                        st.image(overlay_img, use_container_width=True)
                    st.caption(
                        f"Warm highlighted areas indicate visual patterns the model used to identify '{result['prediction'].title()}'."
                    )
            except (httpx.HTTPError, OSError, ValueError, RuntimeError) as e:
                st.info(f"Grad-CAM note: {e}")

else:
    st.info("Please upload an image to start classification.")

st.divider()

st.caption(
    "Image Classification System | Powered by TensorFlow, "
    "FastAPI and Streamlit"
)
