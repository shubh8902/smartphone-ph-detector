"""Authoritative ResNet50V2 + MobileNetV2 + Random Forest pH inference."""

from __future__ import annotations

import numpy as np

from app.model_loader import (
    ENSEMBLE_FEATURE_DIM,
    MOBILENET_FEATURE_DIM,
    RESNET_FEATURE_DIM,
    ModelBundle,
    load_models,
)
from app.preprocessing import (
    ImageInput,
    prepare_rgb_image,
    preprocess_mobilenet_image,
    preprocess_resnet_image,
)


def extract_feature_vectors(
    image: ImageInput, models: ModelBundle | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two 128-element pre-regression-head CNN activations."""
    model_bundle = models if models is not None else load_models()
    rgb_image = prepare_rgb_image(image)

    resnet_batch = preprocess_resnet_image(rgb_image)
    resnet_output = np.asarray(
        model_bundle.resnet_feature_model.predict(resnet_batch, verbose=0)
    )
    if resnet_output.ndim != 2 or resnet_output.shape != (1, RESNET_FEATURE_DIM):
        raise ValueError(
            f"ResNet50V2 features must have shape (1, {RESNET_FEATURE_DIM}); "
            f"got {resnet_output.shape}"
        )

    mobilenet_batch = preprocess_mobilenet_image(rgb_image)
    mobilenet_output = np.asarray(
        model_bundle.mobilenet_feature_model.predict(mobilenet_batch, verbose=0)
    )
    if mobilenet_output.ndim != 2 or mobilenet_output.shape != (
        1,
        MOBILENET_FEATURE_DIM,
    ):
        raise ValueError(
            f"MobileNetV2 features must have shape (1, {MOBILENET_FEATURE_DIM}); "
            f"got {mobilenet_output.shape}"
        )

    return resnet_output[0], mobilenet_output[0]


def predict_ph(image: ImageInput) -> float:
    """Predict one image's continuous pH value with the trained ensemble."""
    models = load_models()
    resnet_features, mobilenet_features = extract_feature_vectors(image, models)
    combined_features = np.concatenate(
        (resnet_features, mobilenet_features), axis=0
    ).reshape(1, -1)
    if combined_features.shape != (1, ENSEMBLE_FEATURE_DIM):
        raise ValueError(
            "Concatenated ResNet50V2 + MobileNetV2 feature vector must have "
            f"shape (1, {ENSEMBLE_FEATURE_DIM}); got {combined_features.shape}"
        )

    prediction = np.asarray(models.random_forest.predict(combined_features))
    if prediction.shape != (1,):
        raise ValueError(
            f"Random Forest must return one prediction per image; got {prediction.shape}"
        )
    return float(prediction[0])
