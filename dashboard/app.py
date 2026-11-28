"""Modern, user-friendly Streamlit dashboard for AI Waste Classification."""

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

# Category Metadata (Icons, Bin Guides, Practical Actions, Eco Facts)
CATEGORY_INFO = {
    "cardboard": {
        "title": "Cardboard Box / Packaging",
        "icon": "📦",
        "bin": "Blue Recycling Bin (Paper & Cardboard)",
        "bin_color": "#1d4ed8",
        "bin_bg": "#dbeafe",
        "action": "Flatten the box to save bin space. Remove any shipping labels, plastic tapes, and staples. Keep dry.",
        "fact": "Recycling 1 ton of cardboard saves 17 trees, 7,000 gallons of water, and 4,000 kW of energy.",
    },
    "glass": {
        "title": "Glass Bottle / Container",
        "icon": "🍾",
        "bin": "Green Recycling Bin (Glass Only)",
        "bin_color": "#047857",
        "bin_bg": "#d1fae5",
        "action": "Rinse thoroughly to remove remaining liquids. Separate metal or plastic lids. Handle carefully to avoid breakage.",
        "fact": "Glass is 100% recyclable endlessly without any loss in purity, strength, or material quality.",
    },
    "metal": {
        "title": "Metal Can / Tin Container",
        "icon": "🥫",
        "bin": "Yellow / Grey Recycling Bin (Metals & Cans)",
        "bin_color": "#b45309",
        "bin_bg": "#fef3c7",
        "action": "Rinse clean of all food or beverage residue. Crush beverage cans if your local collection accepts crushed metal.",
        "fact": "Recycling an aluminum beverage can saves 95% of the energy needed to manufacture a brand-new can from raw bauxite.",
    },
    "paper": {
        "title": "Paper / Newspaper / Documents",
        "icon": "📄",
        "bin": "Blue Recycling Bin (Paper & Fiber)",
        "bin_color": "#1d4ed8",
        "bin_bg": "#dbeafe",
        "action": "Keep completely clean, dry, and unsoiled. Shred sensitive documents before recycling. Avoid food-greased paper.",
        "fact": "Recycled paper produces 73% less air pollution than paper made from virgin wood pulp.",
    },
    "plastic": {
        "title": "Plastic Bottle / Container",
        "icon": "🥤",
        "bin": "Yellow Recycling Bin (Plastics & Containers)",
        "bin_color": "#c2410c",
        "bin_bg": "#ffedd5",
        "action": "Empty all contents and rinse. Flatten the bottle to expel air. Check bottom resin identification code (PETE/HDPE).",
        "fact": "A plastic bottle can take up to 450 years to decompose in nature. Recycling prevents microplastics in oceans.",
    },
    "trash": {
        "title": "Non-Recyclable General Waste",
        "icon": "🗑️",
        "bin": "Black / Dark Grey Bin (General Landfill Waste)",
        "bin_color": "#475569",
        "bin_bg": "#f1f5f9",
        "action": "Bag securely before throwing into the general waste bin. Do not mix with recyclables to avoid contamination.",
        "fact": "Proper waste separation prevents recyclable items from getting contaminated and ending up in landfills.",
    },
}

st.set_page_config(
    page_title="EcoSort AI - Smart Waste Classifier",
    page_icon="♻️",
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
        background: linear-gradient(135deg, #064e3b 0%, #047857 50%, #10b981 100%);
        padding: 30px 36px;
        border-radius: 20px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(8px);
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 12px;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 32px;
        font-weight: 800;
        margin: 0 0 8px 0;
        color: white;
    }
    .hero-desc {
        font-size: 16px;
        opacity: 0.95;
        margin: 0;
        line-height: 1.5;
    }
    .category-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }
    .category-pill {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 500;
        color: white;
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

    /* Framed image */
    .framed-img {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
        border: 1px solid #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-badge">🌿 AI Smart Waste Assistant</div>
        <h1 class="hero-title">Instant Waste Sorting & Recycling Guide</h1>
        <p class="hero-desc">
            Upload any image of a household item or waste material. Our trained MobileNetV2 AI model
            instantly classifies it, directs you to the exact recycling bin, and shares actionable disposal instructions.
        </p>
        <div class="category-pills">
            <span class="category-pill">📦 Cardboard</span>
            <span class="category-pill">🍾 Glass</span>
            <span class="category-pill">🥫 Metal</span>
            <span class="category-pill">📄 Paper</span>
            <span class="category-pill">🥤 Plastic</span>
            <span class="category-pill">🗑️ General Trash</span>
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
            st.success("🟢 AI Engine Online & Ready")
        else:
            st.warning("🟡 API Responded (Model loading)")
    except (httpx.HTTPError, OSError):
        st.info("ℹ️ Local Engine (FastAPI on port 8000)")

    st.markdown("---")
    st.markdown(
        """
        **💡 How It Works:**
        1. Snap or select a photo of waste.
        2. Upload it below (< 10MB).
        3. Read the instant sorting guide & bin color.
        4. Enable Grad-CAM to see AI attention areas.
        """
    )

# File Uploader
uploaded = st.file_uploader(
    "📁 Drag & drop an image or click to browse (JPG, PNG, WEBP)",
    type=["png", "jpg", "jpeg", "webp"],
    help="Select a clear photo of an object (max 10MB).",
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
    with st.spinner("🤖 AI is analyzing your image..."):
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
            st.error("Could not reach API service. Please ensure FastAPI is running.")
            st.stop()

    raw_pred = str(result["prediction"]).strip().lower()
    confidence = max(0.0, min(1.0, float(result["confidence"])))
    info = CATEGORY_INFO.get(
        raw_pred,
        {
            "title": raw_pred.title(),
            "icon": "♻️",
            "bin": "General Disposal Bin",
            "bin_color": "#1e293b",
            "bin_bg": "#f8fafc",
            "action": "Follow municipal waste handling guidelines.",
            "fact": "Proper waste segregation supports a cleaner environment.",
        },
    )

    # Determine confidence badge style
    if confidence >= 0.75:
        badge_cls = "badge-accuracy-high"
        badge_text = f"🟢 High Accuracy Match ({confidence:.1%})"
    elif confidence >= 0.50:
        badge_cls = "badge-accuracy-med"
        badge_text = f"🟡 Moderate Match ({confidence:.1%})"
    else:
        badge_cls = "badge-accuracy-low"
        badge_text = f"🔴 Low Match ({confidence:.1%}) — Check Object"

    # Main Modern Two-Column Layout
    col_img, col_result = st.columns([1, 1.25], gap="large")

    with col_img:
        st.markdown("### 📷 Uploaded Item")
        st.image(image, use_container_width=True)
        st.caption(f"File: **{html.escape(uploaded.name)}** • Size: {len(image_bytes)/1024:.1f} KB")

    with col_result:
        st.markdown(
            f"""
            <div class="result-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="font-size: 13px; font-weight: 700; color: #64748b; text-transform: uppercase;">
                        Detected Item
                    </span>
                    <span class="{badge_cls}">{badge_text}</span>
                </div>
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                    <span style="font-size: 42px;">{info['icon']}</span>
                    <div>
                        <h2 style="margin: 0; font-size: 26px; font-weight: 800; color: #0f172a;">
                            {info['title']}
                        </h2>
                        <span style="font-size: 14px; color: #64748b; font-weight: 500;">
                            Categorized by MobileNetV2 Deep Learning
                        </span>
                    </div>
                </div>
                <div class="bin-card" style="background: {info['bin_bg']}; border: 1.5px solid {info['bin_color']}; color: {info['bin_color']};">
                    <span class="bin-icon">🗑️</span>
                    <div>
                        <div class="bin-label" style="color: {info['bin_color']};">Target Disposal Bin</div>
                        <div class="bin-title">{info['bin']}</div>
                    </div>
                </div>
                <div class="action-box">
                    <strong>✅ Recommended Action:</strong><br>
                    {info['action']}
                </div>
                <div class="fact-box">
                    💡 <strong>Environmental Fact:</strong> {info['fact']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Alternative possibilities (Clean badges instead of a chart!)
        top3 = result.get("top3", [])
        alternatives = [item for item in top3 if item["class"].lower() != raw_pred]
        if alternatives:
            alt_html_chips = ""
            for alt in alternatives:
                c_name = alt["class"].lower()
                c_icon = CATEGORY_INFO.get(c_name, {}).get("icon", "•")
                c_conf = alt["confidence"] * 100
                alt_html_chips += f'<span class="alt-pill">{c_icon} {c_name.title()}: {c_conf:.1f}%</span>'

            st.markdown(
                f"""
                <div style="margin-top: 10px; padding: 12px 16px; background: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0;">
                    <span style="font-size: 12px; font-weight: 700; color: #64748b; text-transform: uppercase;">
                        Alternative Class Probabilities:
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
                            f"contours, and shapes MobileNetV2 used to detect **{info['title']}**."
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
                        f"the model examined to identify **{info['title']}**."
                    )
            except (httpx.HTTPError, OSError, ValueError, RuntimeError) as err:
                st.info(f"Grad-CAM note: {err}")

else:
    st.info("👆 Please select or drag-and-drop an image above to get started.")

st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #94a3b8; font-size: 13px; padding: 12px;">
        EcoSort AI System • Deep Learning by MobileNetV2 • FastAPI & Streamlit Integration
    </div>
    """,
    unsafe_allow_html=True,
)
