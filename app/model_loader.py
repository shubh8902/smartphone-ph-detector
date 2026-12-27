"""Load and validate the trained CNN feature extractors and Random Forest once."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

RESNET_FEATURE_DIM = 128
MOBILENET_FEATURE_DIM = 128
ENSEMBLE_FEATURE_DIM = RESNET_FEATURE_DIM + MOBILENET_FEATURE_DIM

EXPECTED_MODEL_REPO_ID = "shubhamy8902/smartphone-ph-detector-models"
MODEL_FILENAMES = (
    "resnet.keras",
    "mobilenet.keras",
    "meta_resnet_mobilenet_RandomForest.joblib",
)


@dataclass(frozen=True)
class ModelBundle:
    resnet_feature_model: Any
    mobilenet_feature_model: Any
    random_forest: Any


_MODEL_BUNDLE: ModelBundle | None = None
_MODEL_LOCK = Lock()


def _make_feature_extractor(model: Any, model_name: str) -> Any:
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Dense

    _validate_input_shape(model, model_name)
    regression_head = next(
        (
            layer
            for layer in reversed(model.layers)
            if isinstance(layer, Dense) and layer.units == 1
        ),
        None,
    )
    if regression_head is None:
        raise ValueError(
            f"{model_name} has no final Dense(1) regression head; "
            "cannot select the notebook's pre-head features"
        )

    return Model(
        inputs=model.inputs,
        outputs=regression_head.input,
        name=f"{model_name.lower()}_penultimate_features",
    )


def _validate_input_shape(model: Any, model_name: str) -> None:
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError(f"{model_name} must have exactly one image input")
        input_shape = input_shape[0]

    if tuple(input_shape[1:]) != (224, 224, 3):
        raise ValueError(
            f"{model_name} input shape must be (batch, 224, 224, 3); "
            f"got {input_shape}"
        )


def _validate_feature_model(feature_model: Any, expected_dimension: int, name: str) -> None:
    dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
    output = np.asarray(feature_model(dummy_input, training=False))
    if output.ndim != 2 or output.shape != (1, expected_dimension):
        raise ValueError(
            f"{name} feature output must have shape (1, {expected_dimension}); "
            f"got {output.shape}"
        )


def _download_model_files() -> dict[str, str]:
    configured_directory = os.environ.get("MODEL_DIR", "").strip()
    if configured_directory:
        local_directory = Path(configured_directory)
        local_paths = {
            filename: local_directory / filename for filename in MODEL_FILENAMES
        }
        if all(path.is_file() for path in local_paths.values()):
            return {filename: str(path) for filename, path in local_paths.items()}
        raise FileNotFoundError(
            f"MODEL_DIR {str(local_directory)!r} does not contain all required "
            "model artifacts."
        )

    repo_id = os.environ.get("MODEL_REPO_ID", "").strip()
    if not repo_id:
        raise RuntimeError(
            "MODEL_REPO_ID is required and must be "
            f"{EXPECTED_MODEL_REPO_ID!r}."
        )
    if repo_id != EXPECTED_MODEL_REPO_ID:
        raise RuntimeError(
            f"MODEL_REPO_ID must be {EXPECTED_MODEL_REPO_ID!r}; "
            "other repositories are not accepted."
        )

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to download inference models from the private "
            "Hugging Face repository. Configure it as a server-side environment "
            "secret and restart the application."
        )

    revision = os.environ.get("MODEL_REVISION", "").strip()
    if not revision:
        raise RuntimeError(
            "MODEL_REVISION must be set to the immutable commit hash containing "
            "the production model artifacts."
        )
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise RuntimeError(
            "MODEL_REVISION must be a 40-character Hugging Face commit hash; "
            "mutable branches and tags are not accepted."
        )

    from huggingface_hub import HfApi, hf_hub_download

    repository = HfApi().model_info(
        repo_id=repo_id,
        revision=revision,
        token=token,
    )
    if repository.private is not True:
        raise PermissionError(
            f"Hugging Face model repository {repo_id!r} must be private."
        )

    downloaded = {
        filename: hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            revision=revision,
            token=token,
        )
        for filename in MODEL_FILENAMES
    }

    missing = [
        filename
        for filename, path in downloaded.items()
        if not Path(path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Hugging Face Hub did not provide all required model artifacts: "
            + ", ".join(missing)
        )
    return downloaded


def _load_model_bundle() -> ModelBundle:
    model_paths = _download_model_files()

    import joblib
    from tensorflow.keras.models import load_model

    resnet_model = load_model(model_paths["resnet.keras"], compile=False)
    mobilenet_model = load_model(model_paths["mobilenet.keras"], compile=False)
    resnet_feature_model = _make_feature_extractor(resnet_model, "ResNet50V2")
    mobilenet_feature_model = _make_feature_extractor(mobilenet_model, "MobileNetV2")

    _validate_feature_model(
        resnet_feature_model, RESNET_FEATURE_DIM, "ResNet50V2"
    )
    _validate_feature_model(
        mobilenet_feature_model, MOBILENET_FEATURE_DIM, "MobileNetV2"
    )

    random_forest = joblib.load(
        model_paths["meta_resnet_mobilenet_RandomForest.joblib"]
    )
    forest_dimension = getattr(random_forest, "n_features_in_", None)
    if forest_dimension != ENSEMBLE_FEATURE_DIM:
        raise ValueError(
            "Random Forest must accept exactly "
            f"{ENSEMBLE_FEATURE_DIM} features; got {forest_dimension!r}"
        )

    return ModelBundle(
        resnet_feature_model=resnet_feature_model,
        mobilenet_feature_model=mobilenet_feature_model,
        random_forest=random_forest,
    )


def initialize_models() -> ModelBundle:
    """Load and validate the singleton bundle for an application's startup hook."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        with _MODEL_LOCK:
            if _MODEL_BUNDLE is None:
                _MODEL_BUNDLE = _load_model_bundle()
    return _MODEL_BUNDLE


def load_models() -> ModelBundle:
    """Return the process-wide model bundle, initializing it if necessary."""
    return initialize_models()
