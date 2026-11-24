"""Professional Streamlit dashboard for the Image Classifier with FastAPI integration."""

import io
import os
import html

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

DEFAULT_API_URL = os.environ.get(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

# Upload limits
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_ERROR = "Please upload a valid image under 10MB."

st.set_page_config(
    page_title="Image Classifier",
    page_icon="🖼️",
    layout="wide",
)

# Main heading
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

# Modern Upload Box
st.markdown(
    """
    <style>
    [data-testid="stFileUploader"] {
        background: #f7fbf8;
        border: 2px dashed #22a06b;
        border-radius: 16px;
        padding: 18px;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.subheader("📤 Upload Your Image")

uploaded = st.file_uploader(
    "☁️ Drop your image here (JPG, PNG, WEBP)",
    help="Choose or drag and drop an image file (max 10MB).",
)

if uploaded is not None:

    # Check the file size first
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(UPLOAD_ERROR)
        st.stop()

    image_bytes = uploaded.getvalue()

    # Check that the file is a real image
    try:
        opened = Image.open(io.BytesIO(image_bytes))
        if opened.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Unsupported image format")
        image = opened.convert("RGB")

    except (OSError, ValueError, Image.DecompressionBombError):
        st.error(UPLOAD_ERROR)
        st.stop()

    left, right = st.columns(2)

    with left:
        st.subheader("🖼️ Uploaded Image")

        st.image(image, width=350)

    with right:
        st.subheader("📊 Prediction Results")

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
                if exc.response.status_code in (400, 413):
                    st.error(UPLOAD_ERROR)
                else:
                    st.error(
                        "Something went wrong on the server. "
                        "Please try again."
                    )
                st.stop()

            except httpx.RequestError:
                st.error(
                    "Could not connect to API. "
                    "Please make sure FastAPI is running "
                    "(python -m uvicorn api.main:app)."
                )
                st.stop()

        st.success("✅ Prediction completed successfully!")

        # Get prediction details
        prediction = str(result["prediction"]).strip()
        category = prediction.title()

        confidence = max(
            0.0,
            min(1.0, float(result["confidence"]))
        )

        safe_category = html.escape(category)

        # Recycling tips based on predicted category
        recycling_tips = {
            "metal": "♻️ Rinse metal cans and place them in the metal recycling bin.",
            "paper": "📄 Keep paper clean and dry before recycling.",
            "cardboard": "📦 Flatten clean cardboard boxes before recycling.",
            "plastic": "🧴 Rinse plastic containers and check local recycling rules.",
            "glass": "🍾 Rinse glass bottles and jars before recycling.",
            "trash": "🗑️ Separate non-recyclable waste and dispose of it properly.",
        }

        tip = recycling_tips.get(
            prediction.lower(),
            "♻️ Separate this item according to your local recycling guidelines."
        )

        # Color-coded confidence bar
        if confidence >= 0.75:
            bar_color = "#16a34a"
            confidence_label = "High Confidence"
        elif confidence >= 0.50:
            bar_color = "#f59e0b"
            confidence_label = "Medium Confidence"
        else:
            bar_color = "#dc2626"
            confidence_label = "Low Confidence"

        # Result Cards
        st.markdown("### 🎯 Classification Results")

        card1, card2 = st.columns(2)

        with card1:
            with st.container(border=True):
                st.markdown("### 🏷️ Predicted Category")
                st.markdown(f"## {safe_category}")

                st.markdown("**♻️ Recycling Tip**")
                st.info(tip)

        with card2:
            with st.container(border=True):
                st.markdown("### 🎯 Model Confidence")

                st.markdown(
                    f"## {confidence:.2%}"
                )

                st.markdown(
                    f"""
                    <div style="
                        width: 100%;
                        background-color: #e5e7eb;
                        border-radius: 20px;
                        height: 18px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {confidence * 100:.2f}%;
                            background-color: {bar_color};
                            height: 18px;
                            border-radius: 20px;
                        "></div>
                    </div>
                    <p style="
                        color: {bar_color};
                        font-weight: bold;
                        margin-top: 8px;
                    ">
                        {confidence_label}
                    </p>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "🤖 Actual trained model"
            if not result.get("dummy_mode", False)
            else "🧪 Demo prediction mode"
        )

    st.divider()

    # Top 3 Predictions Chart
    st.subheader("📈 Top 3 Predictions")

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
    st.info("👆 Please upload an image to start classification.")

st.divider()

st.caption(
    "Image Classification System | Powered by TensorFlow, "
    "FastAPI and Streamlit"
)