from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as preprocess_mobilenet_reference,
)
from tensorflow.keras.applications.resnet50 import (
    preprocess_input as preprocess_resnet_reference,
)
from tensorflow.keras.utils import img_to_array, load_img

from app import model_loader
from app.inference import extract_feature_vectors, predict_ph
from app.model_loader import (
    ENSEMBLE_FEATURE_DIM,
    MOBILENET_FEATURE_DIM,
    RESNET_FEATURE_DIM,
    load_models,
)
from app.preprocessing import prepare_rgb_image
from app.preprocessing import preprocess_mobilenet_image, preprocess_resnet_image
from app.uncertainty import (
    ABSOLUTE_RESIDUAL_RADII,
    DISAGREEMENT_GROUP_VALIDATION_COVERAGE,
    predict_ph_with_uncertainty,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGE_DIRECTORY = REPOSITORY_ROOT / "testing_images"


@pytest.fixture(scope="module")
def model_bundle():
    calls = []

    def local_private_repository_download(
        *, repo_id, filename, repo_type, revision, token
    ):
        calls.append((repo_id, filename, repo_type, revision, token))
        return str(REPOSITORY_ROOT / "models" / filename)

    with (
        patch.dict(
            os.environ,
            {
                "HF_TOKEN": "test-only-not-a-credential",
                "MODEL_REPO_ID": model_loader.EXPECTED_MODEL_REPO_ID,
                "MODEL_REVISION": "a" * 40,
            },
        ),
        patch(
            "huggingface_hub.hf_hub_download",
            side_effect=local_private_repository_download,
        ),
        patch(
            "huggingface_hub.HfApi.model_info",
            return_value=SimpleNamespace(private=True),
        ),
    ):
        model_loader._MODEL_BUNDLE = None
        bundle = load_models()

    assert [call[1] for call in calls] == list(model_loader.MODEL_FILENAMES)
    assert all(
        call[0] == model_loader.EXPECTED_MODEL_REPO_ID
        and call[2] == "model"
        and call[3] == "a" * 40
        and call[4] == "test-only-not-a-credential"
        for call in calls
    )
    yield bundle
    model_loader._MODEL_BUNDLE = None


@pytest.fixture(scope="module")
def smoke_results(model_bundle):
    image_paths = sorted(TEST_IMAGE_DIRECTORY.glob("*.jpg"))
    assert len(image_paths) == 5, (
        f"Expected the five deployment smoke-test images in {TEST_IMAGE_DIRECTORY}; "
        f"found {len(image_paths)}"
    )

    results = []
    for image_path in image_paths:
        known_ph = float(image_path.stem)
        with Image.open(image_path) as image:
            resnet_features, mobilenet_features = extract_feature_vectors(
                image, model_bundle
            )
        combined_features = np.concatenate(
            (resnet_features, mobilenet_features)
        ).reshape(1, -1)
        assert combined_features.shape == (1, ENSEMBLE_FEATURE_DIM)
        prediction = float(model_bundle.random_forest.predict(combined_features)[0])
        assert np.isfinite(prediction)
        results.append(
            (image_path.name, known_ph, prediction, resnet_features, mobilenet_features)
        )

    return results


def test_rgb_conversion_and_224_resize():
    rgba = Image.new("RGBA", (17, 9), (23, 67, 149, 0))

    prepared = prepare_rgb_image(rgba)

    assert prepared.mode == "RGB"
    assert prepared.size == (224, 224)
    assert prepared.getpixel((0, 0)) == (23, 67, 149)


def test_all_smoke_image_resizes_match_notebook_loader_and_ignore_exif_orientation():
    image_paths = sorted(TEST_IMAGE_DIRECTORY.glob("*.jpg"))
    assert len(image_paths) == 5

    for image_path in image_paths:
        with Image.open(image_path) as source:
            assert source.getexif().get(274) == 6

        notebook_rgb = img_to_array(
            load_img(image_path, target_size=(224, 224), color_mode="rgb")
        )
        production_rgb = np.asarray(prepare_rgb_image(image_path), dtype=np.float32)

        assert production_rgb.shape == (224, 224, 3)
        assert np.array_equal(production_rgb, notebook_rgb), image_path.name


def test_smoke_features_match_notebook_preprocessing_reference(
    model_bundle, smoke_results
):
    image_paths = sorted(TEST_IMAGE_DIRECTORY.glob("*.jpg"))
    assert len(image_paths) == 5

    reference_pixels = np.stack(
        [
            img_to_array(
                load_img(
                    image_path, target_size=(224, 224), color_mode="rgb"
                )
            )
            for image_path in image_paths
        ]
    )
    reference_resnet_input = preprocess_resnet_reference(reference_pixels.copy())
    reference_mobilenet_input = preprocess_mobilenet_reference(
        reference_pixels.copy()
    )
    production_resnet_inputs = []
    production_mobilenet_inputs = []
    for image_path in image_paths:
        production_rgb = prepare_rgb_image(image_path)
        production_resnet_inputs.append(
            preprocess_resnet_image(production_rgb)[0]
        )
        production_mobilenet_inputs.append(
            preprocess_mobilenet_image(production_rgb)[0]
        )

    production_resnet_inputs = np.stack(production_resnet_inputs)
    production_mobilenet_inputs = np.stack(production_mobilenet_inputs)
    np.testing.assert_array_equal(production_resnet_inputs, reference_resnet_input)
    np.testing.assert_array_equal(
        production_mobilenet_inputs, reference_mobilenet_input
    )

    reference_resnet_features = np.asarray(
        model_bundle.resnet_feature_model.predict(
            reference_resnet_input, verbose=0
        )
    )
    reference_mobilenet_features = np.asarray(
        model_bundle.mobilenet_feature_model.predict(
            reference_mobilenet_input, verbose=0
        )
    )
    production_features = [
        (result[3], result[4]) for result in smoke_results
    ]
    for index, (production_resnet, production_mobilenet) in enumerate(
        production_features
    ):
        np.testing.assert_allclose(
            production_resnet,
            reference_resnet_features[index],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            production_mobilenet,
            reference_mobilenet_features[index],
            rtol=1e-5,
            atol=1e-5,
        )

    reference_combined = np.concatenate(
        (reference_resnet_features, reference_mobilenet_features), axis=1
    )
    production_combined = np.concatenate(
        (
            np.stack([features[0] for features in production_features]),
            np.stack([features[1] for features in production_features]),
        ),
        axis=1,
    )
    assert reference_combined.shape == (5, ENSEMBLE_FEATURE_DIM)
    np.testing.assert_allclose(
        production_combined, reference_combined, rtol=1e-5, atol=1e-5
    )
    reference_predictions = np.asarray(
        model_bundle.random_forest.predict(reference_combined)
    )
    production_predictions = np.asarray(
        model_bundle.random_forest.predict(production_combined)
    )
    np.testing.assert_allclose(
        production_predictions, reference_predictions, rtol=0, atol=1e-9
    )


def test_resnet_and_mobilenet_feature_shapes(smoke_results):
    assert len(smoke_results) == 5
    _, _, _, resnet_features, mobilenet_features = smoke_results[0]

    assert resnet_features.shape == (RESNET_FEATURE_DIM,)
    assert mobilenet_features.shape == (MOBILENET_FEATURE_DIM,)


def test_concatenated_features_have_256_dimensions(smoke_results):
    assert len(smoke_results) == 5
    _, _, _, resnet_features, mobilenet_features = smoke_results[0]

    combined_features = np.concatenate(
        (resnet_features, mobilenet_features)
    ).reshape(1, -1)
    assert combined_features.shape == (1, ENSEMBLE_FEATURE_DIM)


def test_random_forest_prediction_and_determinism(smoke_results):
    image_path = TEST_IMAGE_DIRECTORY / smoke_results[0][0]

    _, _, forest_prediction, resnet_features, mobilenet_features = smoke_results[0]
    combined_features = np.concatenate(
        (resnet_features, mobilenet_features)
    ).reshape(1, -1)
    expected_prediction = float(
        load_models().random_forest.predict(combined_features)[0]
    )
    first_prediction = predict_ph(image_path)
    second_prediction = predict_ph(image_path)

    assert isinstance(first_prediction, float)
    assert np.isfinite(first_prediction)
    assert first_prediction == forest_prediction == expected_prediction
    assert first_prediction == second_prediction
    assert load_models() is load_models()


def test_predictions_match_validated_smoke_baseline(smoke_results):
    expected_predictions = {
        "1.5.jpg": 1.5100000000,
        "12.0.jpg": 12.0016666667,
        "5.0.jpg": 5.4716666667,
        "7.5.jpg": 7.4966666667,
        "9.5.jpg": 9.4933333333,
    }

    for image_name, _, prediction, _, _ in smoke_results:
        assert prediction == pytest.approx(expected_predictions[image_name], abs=1e-9)


def test_print_five_image_smoke_table(smoke_results):
    print("Image | Known pH | Predicted pH | Absolute Error")
    for image_name, known_ph, predicted_ph, _, _ in smoke_results:
        print(
            f"{image_name} | {known_ph:g} | {predicted_ph:.6f} | "
            f"{abs(known_ph - predicted_ph):.6f}"
        )


def test_uncertainty_reports_tree_disagreement_and_empirical_intervals(
    model_bundle, smoke_results
):
    image_name, _, _, resnet_features, mobilenet_features = smoke_results[0]
    image_path = TEST_IMAGE_DIRECTORY / image_name
    feature_row = np.concatenate(
        (resnet_features, mobilenet_features)
    ).reshape(1, -1)
    tree_predictions = np.asarray(
        [tree.predict(feature_row)[0] for tree in model_bundle.random_forest.estimators_]
    )

    with Image.open(image_path) as image:
        result = predict_ph_with_uncertainty(image)

    assert result["tree_mean"] == pytest.approx(float(tree_predictions.mean()))
    assert result["tree_median"] == pytest.approx(float(np.median(tree_predictions)))
    assert result["tree_std"] == pytest.approx(float(tree_predictions.std()))
    assert result["tree_min"] == pytest.approx(float(tree_predictions.min()))
    assert result["tree_max"] == pytest.approx(float(tree_predictions.max()))
    assert result["prediction"] == pytest.approx(
        float(model_bundle.random_forest.predict(feature_row)[0])
    )
    assert result["uncertainty"] == ABSOLUTE_RESIDUAL_RADII[0.95]
    assert result["lower_bound"] == pytest.approx(
        result["prediction"] - ABSOLUTE_RESIDUAL_RADII[0.95]
    )
    assert result["upper_bound"] == pytest.approx(
        result["prediction"] + ABSOLUTE_RESIDUAL_RADII[0.95]
    )
    assert result["confidence_score"] == pytest.approx(
        DISAGREEMENT_GROUP_VALIDATION_COVERAGE[
            result["confidence_calibration_group"]
        ]
        * 100
    )
    assert result["confidence_score_meaning"] == (
        "Historical 95% prediction-interval coverage for validation samples with "
        "similar model disagreement. This is a group-level validation statistic, "
        "not the probability that this individual prediction is correct."
    )
    assert result["interval_empirical_coverage"]["95"]["validation"] == pytest.approx(
        463 / 486
    )
