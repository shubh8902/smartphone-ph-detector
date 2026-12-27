from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter

from app.image_quality import assess_image_quality


def _checkerboard(size: tuple[int, int] = (640, 480), brightness: int = 128) -> Image.Image:
    image = Image.new("RGB", size, (brightness, brightness, brightness))
    draw = ImageDraw.Draw(image)
    tile_size = 16
    for y in range(0, size[1], tile_size):
        for x in range(0, size[0], tile_size):
            if (x // tile_size + y // tile_size) % 2:
                draw.rectangle(
                    (x, y, min(x + tile_size - 1, size[0]), min(y + tile_size - 1, size[1])),
                    fill=(min(255, brightness + 80),) * 3,
                )
    return image


def test_clear_well_lit_image_is_good():
    assessment = assess_image_quality(_checkerboard())

    assert assessment.quality_status == "good"
    assert assessment.quality_score == 100.0
    assert assessment.warnings == []
    assert not assessment.should_reject


def test_lower_resolution_image_is_acceptable_with_warning():
    assessment = assess_image_quality(_checkerboard((200, 300)))

    assert assessment.quality_status == "acceptable"
    assert assessment.quality_score < 80
    assert assessment.warnings[0] == "Image quality may affect prediction accuracy."
    assert not assessment.should_reject


def test_obviously_blurry_image_is_rejected():
    blurred = _checkerboard().filter(ImageFilter.GaussianBlur(radius=30))

    assessment = assess_image_quality(blurred)

    assert assessment.quality_status == "rejected"
    assert assessment.should_reject
    assert "blurry" in assessment.message


def test_extremely_dark_or_bright_image_is_rejected_without_color_rules():
    dark = assess_image_quality(Image.new("RGB", (640, 480), (2, 2, 2)))
    bright = assess_image_quality(Image.new("RGB", (640, 480), (252, 252, 252)))

    assert dark.quality_status == "rejected"
    assert "dark" in dark.message
    assert bright.quality_status == "rejected"
    assert "overexposed" in bright.message


def test_tiny_and_extreme_aspect_ratio_images_are_rejected():
    tiny = assess_image_quality(_checkerboard((32, 24)))
    narrow = assess_image_quality(_checkerboard((1000, 80)))

    assert tiny.quality_status == "rejected"
    assert "too small" in tiny.message
    assert narrow.quality_status == "rejected"


def test_non_image_input_is_reported_as_rejected():
    assessment = assess_image_quality("not an image")  # type: ignore[arg-type]

    assert assessment.quality_status == "rejected"
    assert assessment.quality_score == 0.0
    assert assessment.warnings == ["Image could not be decoded."]
