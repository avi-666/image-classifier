"""Photo Identifier — clean Streamlit app for recognizing everyday objects and sorting materials."""

from __future__ import annotations

import base64
import io
import os
from typing import Any

import httpx
import streamlit as st
from PIL import Image

DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/predict")

MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_ERROR = "Please upload a valid image under 10MB."

st.set_page_config(
    page_title="Photo Identifier",
    page_icon=":material/photo_camera:",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False, max_entries=32)
def request_prediction(
    api_url: str,
    image_bytes: bytes,
    filename: str,
    content_type: str,
) -> dict[str, Any]:
    """Send image bytes to FastAPI and cache the parsed response."""
    response = httpx.post(
        api_url,
        files={"file": (filename, image_bytes, content_type)},
        timeout=60.0,
    )
    response.raise_for_status()
    return dict(response.json())


@st.cache_data(show_spinner=False, max_entries=16)
def request_attention_map(
    explain_url: str,
    image_bytes: bytes,
    filename: str,
    content_type: str,
) -> bytes | None:
    """Fetch the Grad-CAM overlay PNG bytes from FastAPI."""
    response = httpx.post(
        explain_url,
        files={"file": (filename, image_bytes, content_type)},
        timeout=30.0,
    )
    if response.status_code != 200:
        return None
    raw_b64 = response.json().get("heatmap_base64", "")
    if not raw_b64:
        return None
    return base64.b64decode(raw_b64)


def check_backend_status(api_url: str) -> tuple[str, str]:
    """Check whether the FastAPI backend is reachable."""
    try:
        health_url = api_url.rsplit("/predict", 1)[0] + "/"
        res = httpx.get(health_url, timeout=1.5)
        if res.status_code == 200 and res.json().get("model_loaded"):
            return "green", "Connected to local service"
        return "orange", "Service responded, still warming up"
    except (httpx.HTTPError, OSError):
        return "gray", "Running in standalone mode"


def confidence_label(score: float) -> tuple[str, str]:
    """Map numeric confidence into human wording and badge color."""
    if score >= 0.75:
        return "Strong match", "green"
    if score >= 0.35:
        return "Likely match", "blue"
    return "Best guess", "orange"


# Sidebar stays light: settings and service status only
with st.sidebar:
    st.subheader("Connection", anchor=False)
    api_url = st.text_input(
        "Backend URL",
        value=DEFAULT_API_URL,
        help="FastAPI endpoint used to classify uploaded photos.",
        key="api_url_input",
    )
    status_color, status_text = check_backend_status(api_url)
    st.badge(status_text, color=status_color)
    st.caption(
        "Supports people, pets, food, electronics, vehicles, plants, everyday items, and recyclables."
    )


# Main header — calm, plain-language entry point
st.title("Photo Identifier", anchor=False)
st.caption(
    "Add a photo of anything around you — people, pets, food, gadgets, packaging, or everyday items — "
    "to see what it is and get practical next steps."
)

source_options = {
    "upload": "Upload a photo",
    "camera": "Take a photo",
}
input_mode = st.segmented_control(
    "Photo source",
    options=list(source_options.keys()),
    format_func=lambda opt: source_options[opt],
    default="upload",
    label_visibility="collapsed",
    key="photo_source_mode",
)

if input_mode == "camera":
    uploaded = st.camera_input(
        "Point your camera at the item",
        key="camera_capture",
    )
else:
    uploaded = st.file_uploader(
        "Choose a photo or drop it here",
        type=["png", "jpg", "jpeg", "webp"],
        help="Works with JPG, PNG, and WebP photos up to 10 MB.",
        key="photo_uploader",
    )

if uploaded is None:
    st.caption(
        "Works with JPG, PNG, or WebP photos up to 10 MB. "
        "Your photo stays on your machine."
    )
    st.stop()

if uploaded.size > MAX_UPLOAD_BYTES:
    st.error(UPLOAD_ERROR, icon=":material/error:")
    st.stop()

image_bytes = uploaded.getvalue()
try:
    opened = Image.open(io.BytesIO(image_bytes))
    if opened.format not in ("JPEG", "PNG", "WEBP"):
        raise ValueError("Unsupported image format")
    image = opened.convert("RGB")
except (OSError, ValueError, Image.DecompressionBombError):
    st.error(UPLOAD_ERROR, icon=":material/error:")
    st.stop()

mime_type = f"image/{opened.format.lower()}"

with st.spinner("Taking a closer look..."):
    try:
        result = request_prediction(api_url, image_bytes, uploaded.name, mime_type)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 413):
            st.error(UPLOAD_ERROR, icon=":material/error:")
        else:
            st.error(
                "Could not read that photo properly. Try another image.",
                icon=":material/error:",
            )
        st.stop()
    except httpx.RequestError:
        try:
            from src.universal import universal_classify

            result = universal_classify(image)
            result["prediction"] = result["object_name"]
        except (OSError, ValueError, RuntimeError, TypeError):
            st.error(
                "The identification service isn't responding right now.",
                icon=":material/error:",
            )
            st.stop()

object_name = str(result.get("prediction", "Unknown item")).strip()
confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
domain = str(result.get("domain", "Everyday item"))
target_bin = str(result.get("target_bin", "Check material before tossing"))
action = str(result.get("action", "Look at what it's mostly made of before sorting."))
fact = str(result.get("fact", ""))
top_alternatives = result.get("top_alternatives", [])
detected_objects = result.get("detected_objects", [])

match_text, match_color = confidence_label(confidence)
is_living = domain in ("People & portraits", "Animal or pet")

# Side-by-side result view
col_photo, col_details = st.columns([1, 1.35], gap="large")

with col_photo:
    st.image(
        image,
        width="stretch",
        alt=f"Uploaded photo ({uploaded.name})",
    )
    st.caption(
        f"{uploaded.name} · {len(image_bytes) / 1024:.0f} KB · {image.width}×{image.height}"
    )

with col_details:
    with st.container(border=True):
        st.markdown(
            f":{match_color}-badge[{match_text} · {confidence:.0%}] "
            f":gray-badge[{domain}]"
        )
        st.subheader(object_name, anchor=False)
        if is_living:
            st.markdown(f"**Subject:** {target_bin}")
            st.markdown(f"**Summary:** {action}")
        else:
            st.markdown(f"**Where it goes:** {target_bin}")
            st.markdown(f"**What to do:** {action}")
        if fact:
            st.caption(fact)

    if detected_objects:
        spotted_badges = " ".join(
            f":gray-badge[{obj}]" for obj in detected_objects
        )
        st.markdown(f"Also spotted in this photo: {spotted_badges}")

    sensible_alts = [
        alt for alt in top_alternatives if float(alt.get("confidence", 0.0)) >= 0.03
    ]
    if sensible_alts:
        alt_badges = " ".join(
            f":gray-badge[{alt['name']} · {float(alt['confidence']):.0%}]"
            for alt in sensible_alts
        )
        st.markdown(f"Could also be: {alt_badges}")

# Lazy attention-map view (runs only when expanded)
attention = st.expander(
    "See which parts of the photo stood out",
    icon=":material/visibility:",
    on_change="rerun",
    key="attention_map_expander",
)
with attention:
    if attention.open:
        st.caption(
            "Warmer areas show the shapes and textures the model paid the most attention to."
        )
        with st.spinner("Highlighting focus areas..."):
            explain_url = api_url.rsplit("/predict", 1)[0] + "/explain"
            try:
                heatmap_bytes = request_attention_map(
                    explain_url, image_bytes, uploaded.name, mime_type
                )
            except (httpx.HTTPError, OSError):
                heatmap_bytes = None

            if heatmap_bytes is not None:
                overlay_img: Image.Image | None = Image.open(io.BytesIO(heatmap_bytes))
            else:
                try:
                    from src.gradcam import explain_prediction

                    _, _, overlay_img = explain_prediction(image)
                except (OSError, ValueError, RuntimeError, TypeError) as err:
                    overlay_img = None
                    st.caption(f"Focus map isn't available for this photo ({err}).")

            if overlay_img is not None:
                c_orig, c_map = st.columns(2, gap="medium")
                with c_orig:
                    st.image(
                        image,
                        caption="Original photo",
                        width="stretch",
                        alt=f"Original photo of {object_name}",
                    )
                with c_map:
                    st.image(
                        overlay_img,
                        caption="Highlighted focus areas",
                        width="stretch",
                        alt=f"Attention overlay showing regions used to identify {object_name}",
                    )
