"""LensIQ — Modern Visual Object & Material Identifier."""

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
UPLOAD_ERROR = "Please upload a valid image file under 10MB."

st.set_page_config(
    page_title="LensIQ — Visual Identification & Guide",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Design System (Minimal, Human, Elegant)
st.markdown(
    """
    <style>
    /* Clean typography & smooth spacing */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
        letter-spacing: -0.01em;
    }

    /* Top Brand Header */
    .brand-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 0 20px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 24px;
    }
    .brand-logo {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.03em;
    }
    .brand-badge {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        background: rgba(99, 102, 241, 0.12);
        color: #6366f1;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .brand-tagline {
        font-size: 14px;
        color: #64748b;
        margin-top: 4px;
    }

    /* Quick category navigation pills */
    .category-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 16px 0 24px 0;
    }
    .cat-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        font-weight: 500;
        padding: 5px 12px;
        border-radius: 8px;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.16);
        color: #475569;
    }

    /* Clean, non-gimmicky Dropzone */
    [data-testid="stFileUploader"] {
        background: rgba(248, 250, 252, 0.6);
        border: 1.5px dashed rgba(148, 163, 184, 0.4);
        border-radius: 14px;
        padding: 20px 16px;
        transition: all 0.15s ease-in-out;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #6366f1;
        background: rgba(238, 242, 255, 0.5);
    }
    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    /* Modern Detail Cards */
    .overview-card {
        background: #ffffff;
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03), 0 8px 20px rgba(0, 0, 0, 0.04);
        margin-bottom: 16px;
    }

    .meta-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 12px;
    }
    .pill-tag {
        font-size: 12px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        background: rgba(99, 102, 241, 0.08);
        color: #4f46e5;
    }
    .pill-confidence {
        font-size: 12px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        background: rgba(16, 185, 129, 0.1);
        color: #059669;
    }

    .item-title {
        font-size: 28px;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 6px 0;
        color: #0f172a;
    }
    .item-subtitle {
        font-size: 14px;
        color: #64748b;
        margin-bottom: 20px;
    }

    /* Structured Guide Sections */
    .section-box {
        background: #f8fafc;
        border: 1px solid #edf2f7;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .section-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 6px;
    }
    .section-val {
        font-size: 14px;
        font-weight: 600;
        color: #1e293b;
        line-height: 1.5;
    }

    /* Minimal Alternative Chips */
    .alt-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 8px;
    }
    .alt-chip {
        font-size: 12px;
        font-weight: 500;
        padding: 4px 10px;
        border-radius: 6px;
        background: #f1f5f9;
        color: #475569;
        border: 1px solid #e2e8f0;
    }

    /* Footer note */
    .footer-note {
        text-align: center;
        font-size: 12px;
        color: #94a3b8;
        padding: 24px 0 12px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Brand Header
st.markdown(
    """
    <div class="brand-header">
        <div>
            <div class="brand-logo">
                <span>🔍 LensIQ</span>
                <span class="brand-badge">Visual Intelligence</span>
            </div>
            <div class="brand-tagline">
                Identify objects, materials, food, electronics, and disposal methods from any photo.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Category pill bar
st.markdown(
    """
    <div class="category-bar">
        <span class="cat-chip">🐶 Living Animals & Pets</span>
        <span class="cat-chip">🍎 Food & Fresh Produce</span>
        <span class="cat-chip">💻 Consumer Electronics</span>
        <span class="cat-chip">🚗 Vehicles & Transport</span>
        <span class="cat-chip">👕 Apparel & Footwear</span>
        <span class="cat-chip">📦 Recyclable Packaging</span>
        <span class="cat-chip">🛋️ Household & Furniture</span>
        <span class="cat-chip">🪴 Plants & Garden</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar (Technical settings tucked away cleanly)
with st.sidebar:
    st.markdown("### Settings")
    api_url = st.text_input(
        "API Endpoint",
        value=DEFAULT_API_URL,
        help="FastAPI service URL.",
    )

    try:
        health_url = api_url.rsplit("/predict", 1)[0] + "/"
        r = httpx.get(health_url, timeout=2.0)
        if r.status_code == 200 and r.json().get("model_loaded"):
            st.caption("🟢 Backend service online")
        else:
            st.caption("🟡 Connecting to backend...")
    except (httpx.HTTPError, OSError):
        st.caption("ℹ️ Local mode active")

    st.markdown("---")
    st.caption("LensIQ v2.2 • Powered by MobileNetV2 Vision Models")

# File Upload Dropzone
uploaded = st.file_uploader(
    "Choose a photo or drag and drop here",
    type=["png", "jpg", "jpeg", "webp"],
    help="JPEG, PNG, or WebP up to 10MB.",
)

if uploaded is not None:
    # Size check
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(UPLOAD_ERROR)
        st.stop()

    image_bytes = uploaded.getvalue()

    # Image validation
    try:
        opened = Image.open(io.BytesIO(image_bytes))
        if opened.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Unsupported image format")
        image = opened.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error(UPLOAD_ERROR)
        st.stop()

    # Inference call
    with st.spinner("Analyzing image..."):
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
                st.error("Could not process this image. Please try another.")
            st.stop()
        except httpx.RequestError:
            try:
                from src.universal import universal_classify

                result = universal_classify(image)
                result["prediction"] = result["object_name"]
            except (OSError, ValueError, RuntimeError, TypeError):
                st.error("Service unavailable. Please ensure FastAPI is running.")
                st.stop()

    object_name = str(result.get("prediction", "Identified Object")).title()
    confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    domain = result.get("domain", "Everyday Object")
    target_bin = result.get("target_bin", "Standard Municipal Sorting")
    action = result.get("action", "Examine material and follow local guidelines.")
    fact = result.get("fact", "Mindful usage and sorting helps protect natural resources.")
    top_alternatives = result.get("top_alternatives", [])

    # Main Two-Column View
    col_photo, col_info = st.columns([1, 1.25], gap="large")

    with col_photo:
        st.markdown("**Uploaded Image**")
        st.image(image, use_container_width=True)
        st.caption(f"{html.escape(uploaded.name)} • {len(image_bytes)/1024:.1f} KB • {image.width}×{image.height} px")

    with col_info:
        st.markdown(
            f"""
            <div class="overview-card">
                <div class="meta-row">
                    <span class="pill-tag">{html.escape(domain)}</span>
                    <span class="pill-confidence">{confidence:.1%} match</span>
                </div>
                <h1 class="item-title">{html.escape(object_name)}</h1>
                <div class="item-subtitle">Detected via visual pattern analysis</div>

                <div class="section-box">
                    <div class="section-label">Classification & Destination</div>
                    <div class="section-val">{html.escape(target_bin)}</div>
                </div>

                <div class="section-box">
                    <div class="section-label">Recommended Handling</div>
                    <div class="section-val">{html.escape(action)}</div>
                </div>

                <div class="section-box" style="background: #f0fdf4; border-color: #dcfce7;">
                    <div class="section-label" style="color: #15803d;">Key Insight</div>
                    <div class="section-val" style="color: #166534; font-weight: 500; font-size: 13px;">{html.escape(fact)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Alternative possibilities
        if top_alternatives:
            st.markdown(
                '<div style="font-size: 12px; font-weight: 600; color: #64748b; margin-top: 10px;">'
                "Alternative possibilities:</div>",
                unsafe_allow_html=True,
            )
            alt_chips_html = '<div class="alt-row">'
            for alt in top_alternatives:
                a_name = alt.get("name", "Object")
                a_conf = alt.get("confidence", 0.0) * 100
                alt_chips_html += f'<span class="alt-chip">{html.escape(a_name)} ({a_conf:.1f}%)</span>'
            alt_chips_html += "</div>"
            st.markdown(alt_chips_html, unsafe_allow_html=True)

    st.markdown("---")

    # Visual Inspection (Grad-CAM without AI clichés)
    with st.expander("Visual Inspection (Model Attention Map)", expanded=False):
        st.markdown(
            "See the specific regions, contours, and textures in the image that "
            "most strongly influenced this classification."
        )

        show_cam = st.toggle("Overlay attention heatmap", value=False)
        if show_cam:
            with st.spinner("Generating attention map..."):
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

                            c1, c2 = st.columns(2, gap="medium")
                            with c1:
                                st.caption("Original Photo")
                                st.image(image, use_container_width=True)
                            with c2:
                                st.caption("Attention Map Overlay")
                                st.image(heatmap_img, use_container_width=True)

                            st.caption(
                                "Highlighted warm zones represent the structural features "
                                f"used to recognize this {html.escape(object_name)}."
                            )
                    else:
                        from src.gradcam import explain_prediction

                        _, _, overlay_img = explain_prediction(image)
                        c1, c2 = st.columns(2, gap="medium")
                        with c1:
                            st.caption("Original Photo")
                            st.image(image, use_container_width=True)
                        with c2:
                            st.caption("Attention Map Overlay")
                            st.image(overlay_img, use_container_width=True)
                except (httpx.HTTPError, OSError, ValueError, RuntimeError) as err:
                    st.info(f"Visual map info: {err}")

else:
    st.info("Upload any photo above to inspect its details and classification.")

st.markdown(
    """
    <div class="footer-note">
        LensIQ Visual Identifier • Clean Design & Deep Learning
    </div>
    """,
    unsafe_allow_html=True,
)
