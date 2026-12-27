"""Responsive Streamlit interface for the smartphone pH detector."""

from __future__ import annotations

import html
import base64
import hashlib
import os
import warnings
from io import BytesIO
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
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
CAMERA_COMPONENT = components.declare_component(
    "smartph_camera",
    path=str(Path(__file__).resolve().parent / "camera_component"),
)


class CapturedUpload:
    """Small UploadedFile-compatible wrapper for a camera PNG."""

    type = "image/png"
    name = "smartph-camera-capture.png"

    def __init__(self, contents: bytes):
        self._contents = contents

    def getvalue(self) -> bytes:
        return self._contents


def camera_capture() -> CapturedUpload | None:
    """Render the explicit camera control and decode its returned PNG."""
    value = CAMERA_COMPONENT(key="smartph-camera", default=None)
    if not isinstance(value, str) or not value.startswith("data:image/png;base64,"):
        return None
    try:
        return CapturedUpload(base64.b64decode(value.split(",", 1)[1], validate=True))
    except (ValueError, TypeError):
        return None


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


def upload_fingerprint(uploaded_file) -> str:
    """Return a stable fingerprint so camera captures are analyzed once."""
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def analyze_image(uploaded_file) -> None:
    """Run the unchanged validation and inference pipeline for one upload."""
    image = decode_image(uploaded_file)
    quality = assess_image_quality(image)
    if quality.should_reject:
        st.error(quality.message)
        if quality.warnings:
            st.warning(" ".join(quality.warnings))
        return

    with st.spinner("Checking the image and estimating pH..."):
        load_application_models()
        result = predict_ph_with_uncertainty(image)
    st.session_state["result"] = result
    st.session_state["quality"] = quality


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
          --ink: #102a2b;
          --ink-soft: #577071;
          --paper: #f6faf8;
          --panel: rgba(255, 255, 255, .82);
          --line: #dce9e3;
          --teal: #087f79;
          --teal-dark: #075d5a;
          --mint: #dff4e9;
          --lime: #d7ef75;
          --coral: #ef806a;
        }

        .stApp {
          background:
            radial-gradient(circle at 8% 4%, rgba(215, 239, 117, .28), transparent 24rem),
            radial-gradient(circle at 92% 12%, rgba(126, 211, 191, .18), transparent 28rem),
            var(--paper);
          color: var(--ink);
          font-family: 'DM Sans', sans-serif;
        }
        .block-container { max-width: 1180px; padding: 2rem 2rem 3rem; }
        h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: var(--ink); letter-spacing: -.03em; }
        h1 { font-size: clamp(2.35rem, 5vw, 4.65rem); line-height: .96; margin: 0; }
        h2 { font-size: 1.35rem; }
        p { color: var(--ink-soft); }
        [data-testid='stHeader'] { background: transparent; }
        [data-testid='stToolbar'] { right: 1rem; }

        .brand-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3rem; }
        .brand { display: flex; align-items: center; gap: .7rem; color: var(--ink); font-weight: 700; letter-spacing: -.02em; }
        .brand-mark { display: grid; place-items: center; width: 2.25rem; height: 2.25rem; border-radius: .75rem; color: var(--teal-dark); background: var(--lime); font-size: 1.2rem; box-shadow: 0 8px 22px rgba(8, 127, 121, .14); }
        .brand strong { color: var(--teal); }
        .private-pill { border: 1px solid var(--line); border-radius: 999px; padding: .48rem .8rem; color: var(--ink-soft); background: rgba(255,255,255,.55); font-size: .76rem; font-weight: 600; }

        .hero { display: grid; grid-template-columns: 1.06fr .94fr; gap: 3rem; align-items: center; margin-bottom: 2.25rem; }
        .eyebrow { color: var(--teal); font-weight: 700; font-size: .75rem; letter-spacing: .14em; text-transform: uppercase; margin: 0 0 1rem; }
        .hero-copy { font-size: 1.08rem; line-height: 1.6; max-width: 34rem; margin: 1.25rem 0 1.5rem; }
        .hero-note { display: flex; gap: .6rem; align-items: center; color: var(--ink-soft); font-size: .82rem; }
        .hero-note-dot { width: .5rem; height: .5rem; border-radius: 50%; background: #4dbd83; box-shadow: 0 0 0 .28rem rgba(77,189,131,.14); }
        .hero-visual { position: relative; min-height: 245px; border: 1px solid rgba(8,127,121,.12); border-radius: 2rem; overflow: hidden; background: linear-gradient(140deg, #eaf7ed, #e0f2ee); box-shadow: 0 20px 60px rgba(16, 77, 63, .12); }
        .hero-visual:before, .hero-visual:after { content: ''; position: absolute; border-radius: 50%; filter: blur(1px); }
        .hero-visual:before { width: 13rem; height: 13rem; right: -2rem; top: -4rem; background: rgba(215,239,117,.7); }
        .hero-visual:after { width: 10rem; height: 10rem; left: -3rem; bottom: -4rem; background: rgba(126,211,191,.5); }
        .ph-orb { position: absolute; z-index: 1; left: 50%; top: 50%; transform: translate(-50%, -50%); width: 10.4rem; height: 10.4rem; border-radius: 50%; display: grid; place-items: center; background: conic-gradient(#e97e6d 0 20%, #eeb461 20% 34%, #d8e878 34% 48%, #79c88b 48% 61%, #59bfc4 61% 76%, #697bc6 76% 100%); box-shadow: 0 20px 30px rgba(16,42,43,.18); }
        .ph-orb:after { content: 'pH'; display: grid; place-items: center; width: 7.3rem; height: 7.3rem; border-radius: 50%; background: rgba(255,255,255,.88); color: var(--ink); font-family: 'Space Grotesk'; font-size: 2.6rem; font-weight: 700; }
        .hero-label { position: absolute; z-index: 2; right: 1.5rem; bottom: 1.35rem; background: rgba(255,255,255,.72); border: 1px solid rgba(255,255,255,.86); padding: .55rem .75rem; border-radius: .8rem; color: var(--ink); font-size: .74rem; font-weight: 700; }

        .section-label { color: var(--teal); font-size: .73rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; margin: 0 0 .45rem; }
        .workspace { border: 1px solid var(--line); border-radius: 1.6rem; padding: 1.5rem; background: var(--panel); box-shadow: 0 18px 50px rgba(16,42,43,.06); backdrop-filter: blur(12px); }
        .workspace-head { display: flex; align-items: end; justify-content: space-between; gap: 1rem; margin-bottom: 1.2rem; }
        .workspace-head h2 { margin: 0; }
        .workspace-help { margin: 0; font-size: .84rem; }
        [data-testid='stTabs'] button { color: var(--ink-soft); font-weight: 700; }
        [data-testid='stTabs'] button[aria-selected='true'] { color: var(--teal); }
        .desktop-guide { display: flex; gap: .9rem; align-items: center; margin-top: .9rem; padding: .9rem 1rem; border: 1px solid #d9e9e3; border-radius: 1rem; background: #f1f8f5; color: var(--ink-soft); font-size: .8rem; line-height: 1.45; }
        .desktop-guide strong { display: block; color: var(--ink); margin-bottom: .15rem; }
        .guide-icon { flex: 0 0 2.35rem; display: grid; place-items: center; width: 2.35rem; height: 2.35rem; border-radius: .7rem; color: var(--teal-dark); background: var(--mint); }
        [data-testid='stFileUploader'] { border: 1px dashed #a7cbc0; border-radius: 1.15rem; background: rgba(239,250,244,.72); padding: .55rem; }
        [data-testid='stCameraInput'] { border-radius: 1.15rem; overflow: hidden; }
        [data-testid='stFileUploaderDropzone'] { background: transparent; border: 0; }
        [data-testid='stFileUploaderDropzoneInstructions'] { color: var(--ink-soft); }
        .stButton > button { min-height: 3.15rem; border-radius: .85rem; border: 1px solid transparent; font-weight: 700; transition: transform .18s ease, box-shadow .18s ease; }
        .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 10px 22px rgba(8,127,121,.16); }
        .stButton > button[kind='primary'], .stButton > button[data-testid='stBaseButton-primary'] { background: var(--teal); color: #fff !important; -webkit-text-fill-color: #fff; }
        .stButton > button[kind='primary'] *, .stButton > button[data-testid='stBaseButton-primary'] * { color: #fff !important; -webkit-text-fill-color: #fff; }
        [data-testid='stImage'] img { border-radius: 1.15rem; max-height: 430px; object-fit: contain; background: #eef5f1; }

        .result-shell { margin-top: 1.4rem; border-radius: 1.4rem; padding: 1.35rem; color: var(--ink); background: linear-gradient(135deg, #e8f6ec, #eff9f5); border: 1px solid #d0e9dc; }
        .result-kicker { display: flex; justify-content: space-between; align-items: center; color: var(--teal); font-size: .72rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
        .confidence-chip { color: var(--teal-dark); background: #d7efb9; border-radius: 999px; padding: .36rem .62rem; letter-spacing: 0; font-size: .72rem; }
        .result-main { display: flex; align-items: end; gap: .6rem; margin: 1.2rem 0 1.35rem; }
        .result-number { font: 700 clamp(3.8rem, 9vw, 6rem)/.86 'Space Grotesk', sans-serif; letter-spacing: -.08em; color: var(--ink); }
        .result-unit { color: var(--ink-soft); font-size: .9rem; margin-bottom: .35rem; }
        .result-range { margin-left: auto; text-align: right; color: var(--ink-soft); font-size: .78rem; }
        .result-range strong { display: block; color: var(--ink); font: 600 1.2rem 'Space Grotesk', sans-serif; margin-top: .25rem; }
        .scale-wrap { margin: .35rem 0 1.2rem; }
        .scale-track { height: .75rem; border-radius: 999px; background: linear-gradient(90deg, #e97e6d, #eeb461, #d8e878, #79c88b, #59bfc4, #697bc6); position: relative; box-shadow: inset 0 1px 2px rgba(16,42,43,.14); }
        .scale-marker { position: absolute; top: 50%; transform: translate(-50%, -50%); width: 1.45rem; height: 1.45rem; border: 4px solid white; border-radius: 50%; background: var(--ink); box-shadow: 0 3px 10px rgba(16,42,43,.25); }
        .scale-labels { display: flex; justify-content: space-between; margin-top: .45rem; color: var(--ink-soft); font-size: .7rem; }
        .detail-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .65rem; }
        .detail { border: 1px solid rgba(8,127,121,.12); border-radius: .85rem; padding: .75rem; background: rgba(255,255,255,.58); }
        .detail-label { display: block; color: var(--ink-soft); font-size: .68rem; margin-bottom: .25rem; }
        .detail-value { color: var(--ink); font-weight: 700; font-size: .9rem; }
        .quality-box { margin-top: .8rem; border-radius: .95rem; padding: .85rem 1rem; background: rgba(255,255,255,.64); border: 1px solid rgba(8,127,121,.12); }
        .quality-box.good { border-color: rgba(77,189,131,.35); }
        .quality-title { display: flex; justify-content: space-between; gap: 1rem; color: var(--ink); font-weight: 700; font-size: .88rem; }
        .quality-copy { color: var(--ink-soft); font-size: .76rem; margin: .3rem 0 0; }
        .warning-box { color: #835323; background: #fff5dc; border-color: #f0d6a2; }
        .about-strip { display: flex; gap: .8rem; align-items: center; margin-top: 1.4rem; padding: .85rem 1rem; border-top: 1px solid var(--line); color: var(--ink-soft); font-size: .78rem; }
        .footer { display: flex; justify-content: space-between; gap: 1rem; color: #78908c; font-size: .72rem; padding: 1.5rem .25rem 0; }
        @media (max-width: 720px) {
          .block-container { padding: 1rem 1rem 2rem; }
          .brand-row { margin-bottom: 2.25rem; }
          .private-pill { font-size: .68rem; padding: .4rem .58rem; }
          .hero { display: block; margin-bottom: 1.5rem; }
          .hero-visual { min-height: 185px; margin-top: 1.35rem; border-radius: 1.35rem; }
          .ph-orb { width: 7.7rem; height: 7.7rem; }
          .ph-orb:after { width: 5.4rem; height: 5.4rem; font-size: 2rem; }
          .workspace { padding: 1rem; border-radius: 1.2rem; }
          .workspace-head { display: block; }
          .workspace-help { margin-top: .3rem; }
          .result-main { align-items: end; }
          .result-range { font-size: .7rem; }
          .result-range strong { font-size: 1rem; }
          .detail-grid { grid-template-columns: 1fr 1fr; }
          .footer { display: block; line-height: 1.6; }
        }
        @media (min-width: 721px) {
          [data-testid='stTabs'] button:nth-child(2) { display: none; }
        }
        @media (max-width: 390px) {
          .private-pill { display: none; }
          .result-main { display: block; }
          .result-range { text-align: left; margin: .85rem 0 0; }
          .detail-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand"><span class="brand-mark"><svg viewBox="0 0 32 32" width="22" height="22" aria-hidden="true"><path d="M16 3.5c-4.1 6.1-8.4 10.6-8.4 16a8.4 8.4 0 0 0 16.8 0c0-5.4-4.3-9.9-8.4-16Z" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 20.5c.5 2.1 1.7 3.3 3.8 3.7" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><circle cx="24.7" cy="8" r="3.2" fill="currentColor"/><path d="M24.7 6.4v3.2M23.1 8h3.2" stroke="#d7ef75" stroke-width="1.1" stroke-linecap="round"/></svg></span><span>Smart<strong>PH</strong></span></div>
          <div class="private-pill">● Private by design</div>
        </div>
        <div class="hero">
          <div>
            <p class="eyebrow">Smart sensing · smarter chemistry</p>
            <h1>Understand the color.<br>Measure with confidence.</h1>
            <p class="hero-copy">AI-powered smartphone pH estimation using computer vision. Capture or upload a clear indicator-strip image and get a model-based estimate in seconds.</p>
            <div class="hero-note"><span class="hero-note-dot"></span> Images are processed for analysis and not saved</div>
          </div>
          <div class="hero-visual" aria-hidden="true"><div class="ph-orb"></div><div class="hero-label">0 acidic&nbsp;&nbsp;·&nbsp;&nbsp;7 neutral&nbsp;&nbsp;·&nbsp;&nbsp;14 alkaline</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scale(prediction: float) -> None:
    position = min(100.0, max(0.0, prediction / 14.0 * 100.0))
    st.markdown(
        f"""
        <div class="scale-wrap" aria-label="pH scale from 0 to 14, estimate {prediction:.2f}">
          <div class="scale-track"><div class="scale-marker" style="left:{position:.2f}%"></div></div>
          <div class="scale-labels"><span>0 · acidic</span><span>7 · neutral</span><span>14 · alkaline</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict, quality) -> None:
    prediction = float(result["prediction"])
    lower = float(result["lower_bound"])
    upper = float(result["upper_bound"])
    confidence = float(result["confidence_score"])
    quality_status = html.escape(quality.quality_status.title())
    quality_message = html.escape(quality.message)
    quality_class = "good" if quality.quality_status == "good" else ""

    st.markdown(
        f"""
        <div class="result-shell" aria-live="polite">
          <div class="result-kicker"><span>Your estimate</span><span class="confidence-chip">{html.escape(str(result['confidence_label']))} confidence</span></div>
          <div class="result-main"><div><div class="result-number">{prediction:.2f}</div><div class="result-unit">estimated pH</div></div><div class="result-range">95% model range<strong>{lower:.2f} – {upper:.2f}</strong></div></div>
        """,
        unsafe_allow_html=True,
    )
    render_scale(prediction)
    st.markdown(
        f"""
          <div class="detail-grid">
            <div class="detail"><span class="detail-label">Confidence score</span><span class="detail-value">{confidence:.1f}/100</span></div>
            <div class="detail"><span class="detail-label">Image quality</span><span class="detail-value">{quality_status} · {quality.quality_score:.0f}/100</span></div>
            <div class="detail"><span class="detail-label">Model interval</span><span class="detail-value">{float(result['interval_level']) * 100:.0f}% held-out</span></div>
          </div>
          <div class="quality-box {quality_class}"><div class="quality-title"><span>Image quality check</span><span>{quality.quality_score:.0f}/100</span></div><p class="quality-copy">{quality_message}</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if quality.warnings:
        st.warning(" ".join(quality.warnings))
    st.caption(result["note"])


def render_footer() -> None:
    st.markdown(
        """
        <div class="footer"><span>SmartPH · for informational use, not a laboratory measurement</span><span>Computer vision for everyday chemistry</span></div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="SmartPH | Smart sensing. Smarter chemistry.", page_icon="assets/smartph-mark.svg", layout="wide", initial_sidebar_state="collapsed")
inject_styles()
render_header()

st.markdown('<div class="workspace"><div class="workspace-head"><div><p class="section-label">Step 01</p><h2>Bring your indicator strip</h2></div><p class="workspace-help">Use even light and keep the strip in focus.</p></div>', unsafe_allow_html=True)
upload_tab, camera_tab = st.tabs(["Upload from Gallery", "Capture Image"])
with upload_tab:
    uploaded_file = st.file_uploader(
        "Drop a JPG, PNG or WebP here",
        type=["jpg", "jpeg", "png", "webp"],
        help="Maximum size: 10 MB. The original file is sent unchanged for backend analysis.",
        label_visibility="visible",
    )
    st.markdown(
        """
        <div class="desktop-guide">
          <div class="guide-icon"><svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="7" y="3" width="10" height="18" rx="2"/><path d="M10 6h4M10 18h4"/></svg></div>
          <div><strong>On a laptop?</strong> Upload an existing strip image here. For a fresh photo, open SmartPH on your smartphone and use Capture Image.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with camera_tab:
    st.caption("Camera access is requested only when you press Start camera. SmartPH prefers the rear-facing camera and closes it immediately after capture.")
    captured_file = camera_capture()

if captured_file is not None:
    captured_fingerprint = upload_fingerprint(captured_file)
    if st.session_state.get("camera_fingerprint") != captured_fingerprint:
        st.session_state["camera_fingerprint"] = captured_fingerprint
        try:
            st.success("Image captured. Starting analysis…")
            analyze_image(captured_file)
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Prediction failed. Please try again.")
elif uploaded_file is not None:
    st.image(uploaded_file, caption="Ready to analyze", use_container_width=True)
    if st.button("Analyze Image  →", type="primary", use_container_width=True):
        try:
            analyze_image(uploaded_file)
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Prediction failed. Please try again.")

st.markdown('</div>', unsafe_allow_html=True)

if "result" in st.session_state and "quality" in st.session_state:
    render_result(st.session_state["result"], st.session_state["quality"])
else:
    st.markdown(
        """
        <div class="about-strip"><span>✦</span><span>Your result will include an estimate, a validation-based range, and a separate image-quality check.</span></div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="about-strip"><span>01</span><span><strong>Capture with care.</strong> Place the strip flat, use soft even light, avoid glare, and keep the full strip in focus.</span></div>
    <div class="about-strip"><span>02</span><span><strong>SmartPH reads the color.</strong> Two vision models extract the strip's visual signature before the calibrated ensemble estimates pH.</span></div>
    <div class="about-strip"><span>03</span><span><strong>Use the result as a guide.</strong> The interval and confidence score summarize model evidence; they are not a laboratory measurement or a per-image probability.</span></div>
    """,
    unsafe_allow_html=True,
)

render_footer()
