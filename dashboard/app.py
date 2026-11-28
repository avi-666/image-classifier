"""Universal AI Object Identifier & Smart Waste Guide Dashboard."""

import base64
import html
import io
import os

import httpx
import streamlit as st
from PIL import Image

DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/predict")

# Upload limits
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_ERROR = "Please upload a valid image under 10MB."

st.set_page_config(
    page_title="OmniVision AI - Universal Object & Waste Identifier",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Modern Custom Styling
st.markdown(
    """
    <style>
    /* Global font & clean layout */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Hero Header Banner */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 40%, #047857 100%);
        padding: 32px 36px;
        border-radius: 20px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.4);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.25);
        border: 1px solid rgba(16, 185, 129, 0.5);
        padding: 5px 16px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 12px;
        text-transform: uppercase;
        color: #6ee7b7;
    }
    .hero-title {
        font-size: 34px;
        font-weight: 800;
        margin: 0 0 10px 0;
        color: #ffffff;
    }
    .hero-desc {
        font-size: 16px;
        opacity: 0.95;
        margin: 0;
        line-height: 1.6;
        color: #e2e8f0;
    }
    .category-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }
    .category-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 5px 14px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        color: #f8fafc;
    }

    /* Drag & Drop Upload Container */
    [data-testid="stFileUploader"] {
        background: #f8fafc;
        border: 2px dashed #10b981;
        border-radius: 18px;
        padding: 24px 20px;
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        background: #f0fdf4;
        border-color: #059669;
    }
    [data-testid="stFileUploader"] * {
        color: #0f172a !important;
    }
    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    /* Result Card Styling */
    .result-card {
        background: #ffffff;
        border-radius: 18px;
        padding: 24px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
        margin-bottom: 16px;
    }
    .badge-accuracy-high {
        background: #dcfce7;
        color: #15803d;
        border: 1px solid #bbf7d0;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .badge-accuracy-med {
        background: #fef3c7;
        color: #b45309;
        border: 1px solid #fde68a;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .badge-accuracy-low {
        background: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fecaca;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }

    /* Bin Card */
    .bin-card {
        border-radius: 14px;
        padding: 16px 18px;
        margin: 14px 0;
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .bin-icon {
        font-size: 28px;
    }
    .bin-label {
        font-size: 12px;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .bin-title {
        font-size: 16px;
        font-weight: 700;
        margin: 2px 0 0 0;
    }

    /* Action & Fact Box */
    .action-box {
        background: #f8fafc;
        border-left: 4px solid #10b981;
        border-radius: 0 12px 12px 0;
        padding: 12px 16px;
        margin: 12px 0;
        font-size: 14px;
        line-height: 1.5;
        color: #1e293b;
    }
    .fact-box {
        background: #f0fdfa;
        border: 1px solid #ccfbf1;
        border-radius: 12px;
        padding: 12px 16px;
        margin-top: 12px;
        font-size: 13px;
        color: #0f766e;
    }

    /* Alternative pills (instead of chart) */
    .alt-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    .alt-pill {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 6px 14px;
        font-size: 13px;
        color: #475569;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-badge">🌐 Universal AI Vision Engine</div>
        <h1 class="hero-title">OmniVision AI — Identify Literally Anything</h1>
        <p class="hero-desc">
            Upload an image of <b>any object</b> — household items, animals & pets, food & organics,
            gadgets & electronics, vehicles, apparel, nature, or waste. The AI instantly identifies what it is,
            classifies its domain, and provides actionable handling, care, or recycling guidelines!
        </p>
        <div class="category-pills">
            <span class="category-pill">🐶 Animals & Pets</span>
            <span class="category-pill">🍎 Food & Organics</span>
            <span class="category-pill">💻 Tech & E-Waste</span>
            <span class="category-pill">🚗 Vehicles</span>
            <span class="category-pill">👟 Apparel & Footwear</span>
            <span class="category-pill">🥤 Recyclable Packaging</span>
            <span class="category-pill">🛋️ Furniture</span>
            <span class="category-pill">🪴 Plants & Nature</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar for settings & connectivity
with st.sidebar:
    st.header("⚙️ System Status")
    api_url = st.text_input(
        "FastAPI Predict Endpoint:",
        value=DEFAULT_API_URL,
        help="FastAPI endpoint URL for predictions.",
    )

    try:
        health_url = api_url.rsplit("/predict", 1)[0] + "/"
        r = httpx.get(health_url, timeout=2.0)
        if r.status_code == 200 and r.json().get("model_loaded"):
            st.success("🟢 Universal AI Engine Online")
        else:
            st.warning("🟡 API Responded (Checking models)")
    except (httpx.HTTPError, OSError):
        st.info("ℹ️ Local Engine Mode (FastAPI on port 8000)")

    st.markdown("---")
    st.markdown(
        """
        **💡 What Can You Upload?**
        - **Living Beings:** Dogs, cats, birds, pets.
        - **Food Items:** Fruits, vegetables, cooked meals.
        - **Technology:** Laptops, phones, headphones.
        - **Recyclable Materials:** Bottles, cans, cardboard.
        - **Everyday Objects:** Chairs, shoes, cars, tools.
        """
    )

# File Uploader
uploaded = st.file_uploader(
    "📁 Drag & drop an image or click to browse (JPG, PNG, WEBP)",
    type=["png", "jpg", "jpeg", "webp"],
    help="Select any photo of an object (max 10MB).",
)

if uploaded is not None:
    # Validate file size
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(UPLOAD_ERROR)
        st.stop()

    image_bytes = uploaded.getvalue()

    # Validate image readability
    try:
        opened = Image.open(io.BytesIO(image_bytes))
        if opened.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Unsupported format")
        image = opened.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error(UPLOAD_ERROR)
        st.stop()

    # API Prediction Call
    with st.spinner("🤖 Universal AI is identifying your object..."):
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
                st.error("Server processing error. Please try another image.")
            st.stop()
        except httpx.RequestError:
            try:
                from src.universal import universal_classify

                result = universal_classify(image)
                result["prediction"] = result["object_name"]
            except (OSError, ValueError, RuntimeError, TypeError):
                st.error("Could not reach API service. Please ensure FastAPI is running.")
                st.stop()

    object_name = str(result.get("prediction", "Unknown Object")).title()
    confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    domain = result.get("domain", "General Real-World Object")
    icon = result.get("icon", "🔍")
    target_bin = result.get("target_bin", "Standard Disposal / Sorting")
    bin_color = result.get("bin_color", "#2563eb")
    bin_bg = result.get("bin_bg", "#dbeafe")
    action = result.get("action", "Follow municipal handling guidelines.")
    fact = result.get("fact", "Practicing mindful usage protects the environment.")
    top_alternatives = result.get("top_alternatives", [])
    waste_info = result.get("waste_info", {})

    # Determine confidence badge style
    if confidence >= 0.75:
        badge_cls = "badge-accuracy-high"
        badge_text = f"🟢 High Match ({confidence:.1%})"
    elif confidence >= 0.35:
        badge_cls = "badge-accuracy-med"
        badge_text = f"🟡 Detected ({confidence:.1%})"
    else:
        badge_cls = "badge-accuracy-low"
        badge_text = f"🔴 Probable Match ({confidence:.1%})"

    # Main Modern Two-Column Layout
    col_img, col_result = st.columns([1, 1.25], gap="large")

    with col_img:
        st.markdown("### 📷 Uploaded Photo")
        st.image(image, use_container_width=True)
        st.caption(f"File: **{html.escape(uploaded.name)}** • Size: {len(image_bytes)/1024:.1f} KB")

    with col_result:
        st.markdown(
            f"""
            <div class="result-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="font-size: 13px; font-weight: 700; color: #64748b; text-transform: uppercase;">
                        {domain}
                    </span>
                    <span class="{badge_cls}">{badge_text}</span>
                </div>
                <div style="display: flex; align-items: center; gap: 14px; margin-bottom: 16px;">
                    <span style="font-size: 46px;">{icon}</span>
                    <div>
                        <h2 style="margin: 0; font-size: 28px; font-weight: 800; color: #0f172a;">
                            {object_name}
                        </h2>
                        <span style="font-size: 14px; color: #64748b; font-weight: 500;">
                            Identified by 1,000-Class Universal Deep Learning Engine
                        </span>
                    </div>
                </div>
                <div class="bin-card" style="background: {bin_bg}; border: 1.5px solid {bin_color}; color: {bin_color};">
                    <span class="bin-icon">{icon}</span>
                    <div>
                        <div class="bin-label" style="color: {bin_color};">Category & Handling Guide</div>
                        <div class="bin-title">{target_bin}</div>
                    </div>
                </div>
                <div class="action-box">
                    <strong>✅ Recommended Handling & Advice:</strong><br>
                    {action}
                </div>
                <div class="fact-box">
                    💡 <strong>Smart Insight & Fact:</strong> {fact}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Alternative possibilities (Clean badges instead of a chart!)
        if top_alternatives:
            alt_html_chips = ""
            for alt in top_alternatives:
                a_name = alt.get("name", "Object")
                a_icon = alt.get("icon", "•")
                a_conf = alt.get("confidence", 0.0) * 100
                alt_html_chips += f'<span class="alt-pill">{a_icon} {a_name}: {a_conf:.1f}%</span>'

            st.markdown(
                f"""
                <div style="margin-top: 10px; padding: 12px 16px; background: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0;">
                    <span style="font-size: 12px; font-weight: 700; color: #64748b; text-transform: uppercase;">
                        Alternative Visual Matches:
                    </span>
                    <div class="alt-container">
                        {alt_html_chips}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Explainable AI: Grad-CAM Visual Attention
    st.markdown("### 🔍 AI Explainability (See Where the Model Looked)")
    st.markdown(
        "Want to know **why** the AI made this decision? Turn on the heatmap to visualize "
        "the exact parts of the image that the neural network focused on."
    )

    show_gradcam = st.toggle(
        "✨ Reveal AI Focus Heatmap (Grad-CAM)",
        value=False,
        help="Visualizes the neural activations from the MobileNetV2 feature layer.",
    )

    if show_gradcam:
        with st.spinner("Generating AI focus heatmap..."):
            try:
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
                    raw_b64 = exp_resp.json().get("heatmap_base64", "")
                    if raw_b64:
                        heatmap_bytes = base64.b64decode(raw_b64)
                        heatmap_img = Image.open(io.BytesIO(heatmap_bytes))

                        col_orig, col_cam = st.columns(2, gap="medium")
                        with col_orig:
                            st.markdown("**Original Image**")
                            st.image(image, use_container_width=True)
                        with col_cam:
                            st.markdown("**AI Focus Heatmap Overlay**")
                            st.image(heatmap_img, use_container_width=True)

                        st.success(
                            f"🔥 The glowing red and yellow zones indicate the primary textures, "
                            f"contours, and shapes MobileNetV2 examined to identify **{object_name}**."
                        )
                else:
                    from src.gradcam import explain_prediction

                    _, _, overlay_img = explain_prediction(image)
                    col_orig, col_cam = st.columns(2, gap="medium")
                    with col_orig:
                        st.markdown("**Original Image**")
                        st.image(image, use_container_width=True)
                    with col_cam:
                        st.markdown("**AI Focus Heatmap Overlay**")
                        st.image(overlay_img, use_container_width=True)

                    st.success(
                        f"🔥 The glowing red and yellow zones highlight the visual patterns "
                        f"the model examined to identify **{object_name}**."
                    )
            except (httpx.HTTPError, OSError, ValueError, RuntimeError) as err:
                st.info(f"Grad-CAM note: {err}")

else:
    st.info("👆 Please select or drag-and-drop any image above to identify it.")

st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #94a3b8; font-size: 13px; padding: 12px;">
        OmniVision AI System • Universal Object Recognition • Powered by MobileNetV2, FastAPI & Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
