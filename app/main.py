"""FastAPI service exposing the smartphone pH inference pipeline."""

from __future__ import annotations

import logging
import warnings
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

from app.image_quality import ImageQualityAssessment, assess_image_quality
from app.model_loader import initialize_models
from app.uncertainty import predict_ph_with_uncertainty

LOGGER = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_MIME_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}
SUPPORTED_FORMATS = frozenset(SUPPORTED_MIME_TYPES.values())

PREDICTION_FAILED_DETAIL = "Prediction failed. Please try again."


class PredictionResponse(BaseModel):
    prediction: float
    uncertainty: float
    lower_bound: float
    upper_bound: float
    confidence_score: float
    confidence_label: str
    tree_mean: float
    tree_std: float
    uncertainty_type: str
    interval_level: float
    confidence_score_meaning: str
    interval_empirical_coverage: dict[str, dict[str, float]]
    note: str
    quality_status: str
    quality_score: float
    warnings: list[str]
    quality_message: str


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    application.state.model_ready = False
    initialize_models()
    application.state.model_ready = True
    try:
        yield
    finally:
        application.state.model_ready = False


app = FastAPI(
    title="Smartphone pH Detector API",
    version="1.0.0",
    lifespan=lifespan,
)
STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")


@app.middleware("http")
async def reject_oversized_request(request, call_next):
    content_length = request.headers.get("content-length")
    if (
        request.url.path == "/predict"
        and content_length is not None
        and content_length.isdigit()
        and int(content_length) > MAX_IMAGE_BYTES + 64 * 1024
    ):
        return JSONResponse(
            status_code=413,
            content={
                "detail": (
                    f"Image upload exceeds the "
                    f"{MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit."
                )
            },
        )
    return await call_next(request)


@app.exception_handler(Exception)
async def handle_unexpected_error(request, error: Exception) -> JSONResponse:
    LOGGER.error(
        "Unhandled API error for %s %s",
        request.method,
        request.url.path,
        exc_info=(type(error), error, error.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": PREDICTION_FAILED_DETAIL},
    )


def _decode_image(contents: bytes, expected_format: str) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as probe:
                image_format = probe.format
                width, height = probe.size
                if image_format not in SUPPORTED_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail="Unsupported image format. Upload a JPEG, PNG, or WebP image.",
                    )
                if image_format != expected_format:
                    raise HTTPException(
                        status_code=415,
                        detail="The uploaded image content does not match its media type.",
                    )
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions exceed the allowed limit.",
                    )
                probe.verify()

            with Image.open(BytesIO(contents)) as decoded:
                decoded.load()
                # Match Keras load_img: keep the stored raster and ignore EXIF orientation.
                return decoded.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid, safely decodable image.",
        ) from None
    except Image.DecompressionBombWarning:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the allowed limit.",
        ) from None


async def _read_image_upload(upload: UploadFile) -> tuple[bytes, str]:
    content_type = (upload.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    expected_format = SUPPORTED_MIME_TYPES.get(content_type)
    if expected_format is None:
        raise HTTPException(
            status_code=415,
            detail="Unsupported media type. Upload a JPEG, PNG, or WebP image.",
        )

    contents = await upload.read(MAX_IMAGE_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image upload exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit.",
        )
    return contents, expected_format


def _public_prediction(
    result: dict,
    quality: ImageQualityAssessment,
) -> PredictionResponse:
    return PredictionResponse(
        prediction=result["prediction"],
        uncertainty=result["uncertainty"],
        lower_bound=result["lower_bound"],
        upper_bound=result["upper_bound"],
        confidence_score=result["confidence_score"],
        confidence_label=result["confidence_label"],
        tree_mean=result["tree_mean"],
        tree_std=result["tree_std"],
        uncertainty_type=result["uncertainty_type"],
        interval_level=result["interval_level"],
        confidence_score_meaning=result["confidence_score_meaning"],
        interval_empirical_coverage=result["interval_empirical_coverage"],
        note=result["note"],
        quality_status=quality.quality_status,
        quality_score=quality.quality_score,
        warnings=quality.warnings,
        quality_message=quality.message,
    )


def _quality_error_response(
    assessment: ImageQualityAssessment,
    status_code: int = 422,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": assessment.message,
            **assessment.as_dict(),
        },
    )


def _invalid_image_assessment(message: str) -> ImageQualityAssessment:
    return ImageQualityAssessment(
        quality_status="rejected",
        quality_score=0.0,
        warnings=["Image could not be decoded."],
        message=message,
    )


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(STATIC_DIRECTORY / "index.html")


@app.get("/health")
async def health() -> dict[str, object]:
    ready = bool(getattr(app.state, "model_ready", False))
    return {
        "status": "healthy" if ready else "starting",
        "model": "ResNet50V2 + MobileNetV2 + RandomForest",
        "ready": ready,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    contents, expected_format = await _read_image_upload(file)
    try:
        image = await run_in_threadpool(_decode_image, contents, expected_format)
    except HTTPException as error:
        if error.status_code == 400:
            assessment = _invalid_image_assessment(error.detail)
            return _quality_error_response(assessment, error.status_code)
        raise
    except Exception:
        LOGGER.exception("Image decoding failed")
        assessment = _invalid_image_assessment(
            "The uploaded file is not a valid, safely decodable image."
        )
        return _quality_error_response(assessment, status_code=400)

    try:
        quality = await run_in_threadpool(assess_image_quality, image)
    except Exception:
        LOGGER.exception("Image quality assessment failed")
        raise HTTPException(
            status_code=500,
            detail="Could not assess this image. Please try again.",
        ) from None
    if quality.should_reject:
        return _quality_error_response(quality)

    try:
        result = await run_in_threadpool(predict_ph_with_uncertainty, image)
        return _public_prediction(result, quality)
    except Exception:
        LOGGER.exception("pH prediction failed")
        raise HTTPException(
            status_code=500,
            detail=PREDICTION_FAILED_DETAIL,
        ) from None
