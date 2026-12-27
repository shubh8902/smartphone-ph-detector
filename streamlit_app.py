"""Streamlit interface for the smartphone pH detector."""

from __future__ import annotations

import warnings
from io import BytesIO
import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.image_quality import assess_image_quality
from app.model_loader import initialize_models
from app.uncertainty import predict_ph_with_uncertainty


def load_streamlit_secrets_into_environment() -> None:
    """Make Community Cloud secrets available to the shared model loader."""
    try:
        for name in ("HF_TOKEN", "MODEL_REPO_ID", "MODEL_REVISION", "MODEL_DIR"):
            if name not in os.environ and name in st.secrets:
                os.environ[name] = str(st.secrets[name])
    except Exception:
        # Local development without a secrets.toml file is supported.
        pass


load_streamlit_secrets_into_environment()

LOCAL_MODEL_DIRECTORY = Path(__file__).resolve().parent / "models"
if all(
    (LOCAL_MODEL_DIRECTORY / filename).is_file()
    for filename in (
        "resnet.keras",
        "mobilenet.keras",
        "meta_resnet_mobilenet_RandomForest.joblib",
    )
):
    os.environ.setdefault("MODEL_DIR", str(LOCAL_MODEL_DIRECTORY))

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
SUPPORTED_MIME_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}


@st.cache_resource(show_spinner=False)
def load_application_models():
    """Load the model bundle once per Streamlit process."""
    return initialize_models()


def decode_image(uploaded_file) -> Image.Image:
    """Validate an upload and return its stored RGB raster."""
    content_type = (uploaded_file.type or "").split(";", maxsplit=1)[0].lower()
    expected_format = SUPPORTED_MIME_TYPES.get(content_type)
    if expected_format is None:
        raise ValueError("Upload a JPEG, PNG, or WebP image.")

    contents = uploaded_file.getvalue()
    if not contents:
        raise ValueError("The uploaded file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise ValueError("The image exceeds the 10 MB upload limit.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as probe:
                if probe.format not in SUPPORTED_FORMATS:
                    raise ValueError("Upload a JPEG, PNG, or WebP image.")
                if probe.format != expected_format:
                    raise ValueError("The file content does not match its media type.")
                if probe.width * probe.height > MAX_IMAGE_PIXELS:
                    raise ValueError("The image dimensions exceed the allowed limit.")
                probe.verify()

            with Image.open(BytesIO(contents)) as decoded:
                decoded.load()
                return decoded.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("The uploaded file is not a valid image.") from None
    except Image.DecompressionBombWarning:
        raise ValueError("The image dimensions exceed the allowed limit.") from None


def render_result(result: dict, quality) -> None:
    prediction = float(result["prediction"])
    lower = float(result["lower_bound"])
    upper = float(result["upper_bound"])

    st.subheader("pH estimate")
    first, second, third = st.columns(3)
    first.metric("Estimated pH", f"{prediction:.2f}")
    second.metric("Estimated range", f"{lower:.2f} – {upper:.2f}")
    third.metric(
        "Prediction confidence",
        f"{float(result['confidence_score']):.1f}/100",
        result["confidence_label"],
    )

    st.progress(min(1.0, max(0.0, prediction / 14.0)), text="pH scale: 0 to 14")
    st.info(result["note"])

    st.subheader("Image quality")
    st.write(
        f"{quality.quality_status.title()} — "
        f"{quality.quality_score:.0f}/100. {quality.message}"
    )
    if quality.warnings:
        st.warning(" ".join(quality.warnings))

    with st.expander("Technical details"):
        st.write(f"Tree disagreement (standard deviation): {result['tree_std']:.4f}")
        st.write(f"Uncertainty type: {result['uncertainty_type']}")
        st.write(f"Interval level: {float(result['interval_level']) * 100:.0f}%")


st.set_page_config(
    page_title="Smartphone pH Detector",
    page_icon="🧪",
    layout="centered",
)

st.title("🧪 Smartphone pH Detector")
st.caption("Capture or upload an image of a pH indicator strip to estimate its pH.")

uploaded_file = st.camera_input("Capture a pH strip")
if uploaded_file is None:
    uploaded_file = st.file_uploader(
        "Or upload a strip image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Use even lighting and keep the strip in focus. Maximum size: 10 MB.",
    )

if uploaded_file is not None:
    st.image(uploaded_file, caption="Selected image", use_container_width=True)
    if st.button("Analyze pH", type="primary", use_container_width=True):
        try:
            image = decode_image(uploaded_file)
            quality = assess_image_quality(image)
            if quality.should_reject:
                st.error(quality.message)
                if quality.warnings:
                    st.warning(" ".join(quality.warnings))
            else:
                with st.spinner("Loading models and analyzing the image..."):
                    load_application_models()
                    result = predict_ph_with_uncertainty(image)
                render_result(result, quality)
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Prediction failed. Please try again.")

st.divider()
st.caption(
    "This is a model-based estimate, not a laboratory measurement. "
    "Uploaded images are processed for prediction and are not saved by the app."
)
