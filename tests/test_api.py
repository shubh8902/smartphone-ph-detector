from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
from PIL import ImageDraw

import app.main as main


def _image_bytes(image_format: str = "PNG", size: tuple[int, int] = (640, 480)) -> bytes:
    image = Image.new("RGBA", size, (64, 128, 192, 0))
    draw = ImageDraw.Draw(image)
    tile_size = 16
    for y in range(0, size[1], tile_size):
        for x in range(0, size[0], tile_size):
            if (x // tile_size + y // tile_size) % 2:
                draw.rectangle(
                    (x, y, min(x + tile_size - 1, size[0]), min(y + tile_size - 1, size[1])),
                    fill=(220, 220, 220, 255),
                )
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _oriented_jpeg_bytes() -> bytes:
    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 199, 199), fill=(230, 40, 30))
    for x in range(10, 390, 20):
        draw.line((x, 0, x, 199), fill=(0, 0, 0), width=2)
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _fake_prediction() -> dict[str, object]:
    return {
        "prediction": 7.42,
        "uncertainty": 1.33,
        "lower_bound": 6.09,
        "upper_bound": 8.75,
        "confidence_score": 93.83,
        "confidence_label": "Moderate",
        "tree_mean": 7.40,
        "tree_std": 0.21,
        "uncertainty_type": "95% held-out absolute-residual interval half-width (pH)",
        "interval_level": 0.95,
        "confidence_score_meaning": "Empirical group-level coverage; not a probability.",
        "interval_empirical_coverage": {
            "95": {"validation": 463 / 486, "test": 470 / 486}
        },
        "note": "Model-based estimate, not laboratory measurement uncertainty.",
        "quality_status": "good",
        "quality_score": 100.0,
        "warnings": [],
        "quality_message": "Image quality is suitable for analysis.",
        "feature_vector": [0.0] * 256,
        "model_path": "must not be exposed",
    }


def _client(monkeypatch) -> TestClient:
    initialized = []
    monkeypatch.setattr(main, "initialize_models", lambda: initialized.append(True))
    monkeypatch.setattr(
        main, "predict_ph_with_uncertainty", lambda _image: _fake_prediction()
    )
    client = TestClient(main.app)
    client._model_init_calls = initialized
    return client


def test_root_and_health(monkeypatch):
    client = _client(monkeypatch)
    with client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Smartphone pH Detector" in page.text
        assert "Capture pH Strip" in page.text
        assert client.get("/health").json() == {
            "status": "healthy",
            "model": "ResNet50V2 + MobileNetV2 + RandomForest",
            "ready": True,
        }
        assert client._model_init_calls == [True]

    assert client.get("/health").json()["ready"] is False


def test_static_frontend_assets_are_served(monkeypatch):
    client = _client(monkeypatch)
    with client:
        stylesheet = client.get("/static/style.css")
        script = client.get("/static/app.js")

    assert stylesheet.status_code == 200
    assert "preview-frame" in stylesheet.text
    assert script.status_code == 200
    assert 'fetch("/predict"' in script.text


def test_predict_returns_safe_json_and_rgb_image(monkeypatch):
    received = []
    client = _client(monkeypatch)
    monkeypatch.setattr(
        main,
        "predict_ph_with_uncertainty",
        lambda image: received.append((image.mode, image.size)) or _fake_prediction(),
    )
    with client:
        response = client.post(
            "/predict",
            files={"file": ("strip.png", _image_bytes(), "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"] == 7.42
    assert payload["lower_bound"] == 6.09
    assert payload["upper_bound"] == 8.75
    assert payload["confidence_label"] == "Moderate"
    assert "feature_vector" not in payload
    assert "model_path" not in payload
    assert received == [("RGB", (640, 480))]
    assert payload["quality_status"] == "good"
    assert payload["quality_score"] == 100.0
    assert payload["warnings"] == []
    assert "quality_score" in payload
    assert "confidence_score" in payload


def test_predict_rejects_unsupported_media_type(monkeypatch):
    client = _client(monkeypatch)
    with client:
        response = client.post(
            "/predict",
            files={"file": ("strip.gif", b"GIF89a", "image/gif")},
        )

    assert response.status_code == 415
    assert response.json()["detail"] == (
        "Unsupported media type. Upload a JPEG, PNG, or WebP image."
    )


def test_predict_rejects_content_type_mismatch(monkeypatch):
    client = _client(monkeypatch)
    with client:
        response = client.post(
            "/predict",
            files={"file": ("strip.jpg", _image_bytes("PNG"), "image/jpeg")},
        )

    assert response.status_code == 415
    assert "does not match" in response.json()["detail"]


def test_predict_preserves_notebook_stored_raster_exif_behavior(monkeypatch):
    received = []
    client = _client(monkeypatch)
    monkeypatch.setattr(
        main,
        "predict_ph_with_uncertainty",
        lambda image: received.append(image.copy()) or _fake_prediction(),
    )
    with client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "portrait.jpg",
                    _oriented_jpeg_bytes(),
                    "image/jpeg",
                )
            },
        )

    assert response.status_code == 200
    assert received[0].mode == "RGB"
    assert received[0].size == (400, 200)
    assert received[0].getpixel((25, 20))[1] < 100
    assert received[0].getpixel((345, 20))[1] > 200


def test_static_frontend_sends_selected_file_without_model_preprocessing(monkeypatch):
    client = _client(monkeypatch)
    with client:
        script = client.get("/static/app.js")

    assert script.status_code == 200
    assert 'form.append("file", selectedFile' in script.text
    assert "prepareUploadFile" not in script.text
    assert "MAX_UPLOAD_DIMENSION" not in script.text
    assert "preprocess_input" not in script.text
    assert 'elements.canvas.toBlob(' in script.text
    assert '"image/png"' in script.text
    assert "camera-capture.png" in script.text


def test_predict_rejects_malformed_image_without_stack_trace(monkeypatch):
    client = _client(monkeypatch)
    with client:
        response = client.post(
            "/predict",
            files={"file": ("broken.png", b"not an image", "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The uploaded file is not a valid, safely decodable image."
    )
    assert response.json()["quality_status"] == "rejected"
    assert response.json()["quality_score"] == 0.0
    assert response.json()["warnings"] == ["Image could not be decoded."]
    assert "Traceback" not in response.text


def test_predict_rejects_dark_image_before_model_inference(monkeypatch):
    called = []
    client = _client(monkeypatch)
    monkeypatch.setattr(
        main,
        "predict_ph_with_uncertainty",
        lambda _image: called.append(True) or _fake_prediction(),
    )
    dark = Image.new("RGB", (640, 480), (2, 2, 2))
    buffer = BytesIO()
    dark.save(buffer, format="PNG")
    with client:
        response = client.post(
            "/predict",
            files={"file": ("dark.png", buffer.getvalue(), "image/png")},
        )

    assert response.status_code == 422
    assert response.json()["quality_status"] == "rejected"
    assert "too dark" in response.json()["detail"]
    assert response.json()["quality_score"] < 20
    assert called == []


def test_predict_rejects_upload_over_size_limit(monkeypatch):
    client = _client(monkeypatch)
    with client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "large.png",
                    b"x" * (main.MAX_IMAGE_BYTES + 1),
                    "image/png",
                )
            },
        )

    assert response.status_code == 413
    assert "limit" in response.json()["detail"]


def test_prediction_failure_is_sanitized(monkeypatch):
    client = _client(monkeypatch)
    monkeypatch.setattr(
        main,
        "predict_ph_with_uncertainty",
        lambda _image: (_ for _ in ()).throw(
            RuntimeError("C:\\private\\model\\file.keras")
        ),
    )
    with client:
        response = client.post(
            "/predict",
            files={"file": ("strip.png", _image_bytes(), "image/png")},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": main.PREDICTION_FAILED_DETAIL}
    assert "private" not in response.text
    assert "Traceback" not in response.text
