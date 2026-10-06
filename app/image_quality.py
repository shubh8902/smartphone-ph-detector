"""Heuristic image suitability checks, separate from model uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

MIN_ACCEPTABLE_DIMENSION = 320
MIN_POOR_DIMENSION = 128
MIN_REJECTED_DIMENSION = 64
MAX_ACCEPTABLE_ASPECT_RATIO = 5.0
MAX_POOR_ASPECT_RATIO = 8.0
MAX_REJECTED_ASPECT_RATIO = 12.0
BLUR_POOR_THRESHOLD = 4.0
BLUR_REJECTED_THRESHOLD = 1.5
DARK_POOR_THRESHOLD = 20.0
DARK_ACCEPTABLE_THRESHOLD = 40.0
BRIGHT_ACCEPTABLE_THRESHOLD = 230.0
BRIGHT_POOR_THRESHOLD = 245.0
BRIGHT_REJECTED_THRESHOLD = 250.0


@dataclass(frozen=True)
class ImageQualityAssessment:
    quality_status: str
    quality_score: float
    warnings: list[str]
    message: str

    @property
    def should_reject(self) -> bool:
        return self.quality_status in {"poor", "rejected"}

    def as_dict(self) -> dict[str, object]:
        return {
            "quality_status": self.quality_status,
            "quality_score": self.quality_score,
            "warnings": self.warnings,
            "quality_message": self.message,
        }


def _thumbnail_metrics(image: Image.Image) -> tuple[float, float]:
    thumbnail = image.convert("L")
    thumbnail.thumbnail((256, 256), Image.Resampling.BILINEAR)
    grayscale = np.asarray(thumbnail, dtype=np.float32)
    padded = np.pad(grayscale, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4 * grayscale
    )
    return float(np.median(grayscale)), float(np.var(laplacian))


def _image_warning(
    min_dimension: int,
    aspect_ratio: float,
    median_luminance: float,
    sharpness: float,
) -> tuple[str | None, str | None]:
    if min_dimension < MIN_REJECTED_DIMENSION:
        return (
            "Image is too small to assess reliably. Please capture a closer, higher-resolution image.",
            "Image is too small to assess reliably.",
        )
    if aspect_ratio > MAX_REJECTED_ASPECT_RATIO:
        return (
            "Image proportions look unusual. Please capture the full strip more directly.",
            "Image proportions are unusually narrow or wide.",
        )
    if median_luminance < 8 or median_luminance >= BRIGHT_REJECTED_THRESHOLD:
        if median_luminance < 8:
            return (
                "The image is too dark. Please move to better lighting and capture the strip again.",
                "The image is extremely dark.",
            )
        return (
            "The image is overexposed. Please reduce glare or move to softer lighting.",
            "The image is extremely bright or overexposed.",
        )
    if sharpness < BLUR_REJECTED_THRESHOLD:
        return (
            "Image appears blurry. Please hold the camera steady and capture the strip again.",
            "The image appears extremely blurry.",
        )

    if min_dimension < MIN_POOR_DIMENSION:
        return (
            "Image resolution may be too low. Please capture a closer, higher-resolution image.",
            "Image resolution is low.",
        )
    if aspect_ratio > MAX_POOR_ASPECT_RATIO:
        return (
            "Image proportions may make the strip difficult to assess. Please capture the full strip.",
            "Image proportions are unusually narrow or wide.",
        )
    if median_luminance < DARK_POOR_THRESHOLD:
        return (
            "The image is too dark. Please move to better lighting and capture the strip again.",
            "The image is very dark.",
        )
    if median_luminance > BRIGHT_POOR_THRESHOLD:
        return (
            "The image is too bright. Please reduce glare or move to softer lighting.",
            "The image is very bright or overexposed.",
        )
    if sharpness < BLUR_POOR_THRESHOLD:
        return (
            "Image appears blurry. Please hold the camera steady and capture the strip again.",
            "The image appears blurry.",
        )

    warnings: list[str] = []
    if min_dimension < MIN_ACCEPTABLE_DIMENSION:
        warnings.append("Image resolution is lower than recommended.")
    if aspect_ratio > MAX_ACCEPTABLE_ASPECT_RATIO:
        warnings.append("Image proportions are unusually narrow or wide.")
    if median_luminance < DARK_ACCEPTABLE_THRESHOLD:
        warnings.append("The image may be too dark.")
    if median_luminance > BRIGHT_ACCEPTABLE_THRESHOLD:
        warnings.append("The image may be too bright.")
    if sharpness < 8.0:
        warnings.append("The image may be blurry.")
    if warnings:
        warnings.insert(0, "Image quality may affect prediction accuracy.")
        return "Image quality may affect prediction accuracy.", "; ".join(warnings)
    return None, None


def assess_image_quality(image: Image.Image) -> ImageQualityAssessment:
    """Assess image suitability using coarse luminance, sharpness, and geometry."""
    if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
        return ImageQualityAssessment(
            quality_status="rejected",
            quality_score=0.0,
            warnings=["Image could not be decoded."],
            message="This file is not a valid image. Choose a valid JPEG, PNG, or WebP image.",
        )

    width, height = image.size
    min_dimension = min(width, height)
    aspect_ratio = max(width, height) / min_dimension
    median_luminance, sharpness = _thumbnail_metrics(image)

    rejection_message, reason = _image_warning(
        min_dimension,
        aspect_ratio,
        median_luminance,
        sharpness,
    )
    if reason is None:
        quality_status = "good"
        warnings: list[str] = []
        message = "Image quality is suitable for analysis."
    elif rejection_message == "Image quality may affect prediction accuracy.":
        quality_status = "acceptable"
        warnings = reason.split("; ")
        message = rejection_message
    else:
        is_hard_rejection = (
            min_dimension < MIN_REJECTED_DIMENSION
            or aspect_ratio > MAX_REJECTED_ASPECT_RATIO
            or median_luminance < 8
            or median_luminance >= BRIGHT_REJECTED_THRESHOLD
            or sharpness < BLUR_REJECTED_THRESHOLD
        )
        quality_status = "rejected" if is_hard_rejection else "poor"
        warnings = [reason]
        message = rejection_message

    score = 100.0
    if min_dimension < MIN_ACCEPTABLE_DIMENSION:
        score -= 25.0 * (MIN_ACCEPTABLE_DIMENSION - min_dimension) / MIN_ACCEPTABLE_DIMENSION
    if sharpness < 12.0:
        score -= 45.0 * (12.0 - sharpness) / 12.0
    if median_luminance < DARK_ACCEPTABLE_THRESHOLD:
        score -= 25.0 * (DARK_ACCEPTABLE_THRESHOLD - median_luminance) / DARK_ACCEPTABLE_THRESHOLD
    elif median_luminance > BRIGHT_ACCEPTABLE_THRESHOLD:
        score -= 25.0 * (median_luminance - BRIGHT_ACCEPTABLE_THRESHOLD) / (
            255.0 - BRIGHT_ACCEPTABLE_THRESHOLD
        )
    if aspect_ratio > MAX_ACCEPTABLE_ASPECT_RATIO:
        score -= min(25.0, 25.0 * (aspect_ratio - MAX_ACCEPTABLE_ASPECT_RATIO) / 8.0)
    if quality_status == "rejected":
        score = min(score, 19.0)
    elif quality_status == "poor":
        score = min(score, 49.0)
    elif quality_status == "acceptable":
        score = min(score, 79.0)

    return ImageQualityAssessment(
        quality_status=quality_status,
        quality_score=round(max(0.0, score), 1),
        warnings=warnings,
        message=message,
    )
