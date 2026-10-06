"""Held-out-residual intervals and Random Forest disagreement diagnostics.

Intervals use split-conformal absolute-residual radii calibrated on the
notebook's 486 held-out validation predictions. Tree disagreement is reported
separately and is not interpreted as prediction error.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.inference import extract_feature_vectors
from app.model_loader import ENSEMBLE_FEATURE_DIM, load_models
from app.preprocessing import ImageInput

CALIBRATION_SAMPLE_COUNT = 486
CALIBRATION_SOURCE = "notebook best_validation_predictions.csv"
CALIBRATION_METHOD = "finite-sample split-conformal absolute residual"
DEFAULT_INTERVAL_LEVEL = 0.95

# Order statistics at ceil((n + 1) * level), with n=486 calibration residuals.
ABSOLUTE_RESIDUAL_RADII = {
    0.80: 0.585,
    0.90: 0.990,
    0.95: 1.330,
}

RESIDUAL_DIAGNOSTICS = {
    "mae": 0.4273353909465021,
    "rmse": 0.6420931411922758,
    "mean_residual": -0.009475308641975329,
    "residual_standard_deviation_sample": 0.6426847630512696,
    "median_absolute_error": 0.33416666666666694,
    "absolute_error_quantile_90": 0.9866666666666664,
    "absolute_error_quantile_95": 1.260416666666667,
    "maximum_absolute_error": 5.573333333333334,
    "residual_skewness": -1.3117791087268347,
    "residual_excess_kurtosis": 12.41563250710494,
    "shapiro_wilk_statistic": 0.8988414272536766,
    "shapiro_wilk_p_value": 2.1102354614665134e-17,
}

INTERVAL_COVERAGE = {
    0.80: {"validation": 390 / 486, "test": 410 / 486},
    0.90: {"validation": 439 / 486, "test": 456 / 486},
    0.95: {"validation": 463 / 486, "test": 470 / 486},
}

# Tree-standard-deviation tertiles calculated from the 486 held-out validation
# feature rows; coverage is the fraction in each group inside the global 95%
# validation-calibrated interval.
DISAGREEMENT_TERTILE_EDGES = (0.13905301521230348, 0.23900255693657768)
DISAGREEMENT_GROUP_VALIDATION_COUNTS = (162, 162, 162)
DISAGREEMENT_GROUP_VALIDATION_COVERAGE = (
    156 / 162,
    152 / 162,
    155 / 162,
)
DISAGREEMENT_GROUP_TEST_COVERAGE = (
    188 / 195,
    142 / 147,
    140 / 144,
)
DISAGREEMENT_CONFIDENCE_SCORE_NAME = "prediction confidence score"
CONFIDENCE_SCORE_MEANING = (
    "Historical 95% prediction-interval coverage for validation samples with "
    "similar model disagreement. This is a group-level validation statistic, "
    "not the probability that this individual prediction is correct."
)


def _confidence_group(tree_std: float) -> int:
    return int(np.searchsorted(DISAGREEMENT_TERTILE_EDGES, tree_std, side="right"))


def _confidence_label(score: float) -> str:
    if score >= 95.0:
        return "High"
    if score >= 90.0:
        return "Moderate"
    return "Low"


def _interval(prediction: float, radius: float) -> dict[str, float]:
    return {
        "lower_bound": float(prediction - radius),
        "upper_bound": float(prediction + radius),
        "half_width": float(radius),
    }


def predict_ph_with_uncertainty(image: ImageInput) -> dict[str, Any]:
    """Predict pH and return empirical intervals and tree-disagreement values.

    The default bounds are a validation-calibrated 95% split-conformal
    interval. They are not a per-image probability statement.
    """
    models = load_models()
    resnet_features, mobilenet_features = extract_feature_vectors(image, models)
    feature_row = np.concatenate((resnet_features, mobilenet_features)).reshape(1, -1)
    if feature_row.shape != (1, ENSEMBLE_FEATURE_DIM):
        raise ValueError(
            f"Ensemble input must have shape (1, {ENSEMBLE_FEATURE_DIM}); "
            f"got {feature_row.shape}"
        )

    forest = models.random_forest
    estimators = getattr(forest, "estimators_", None)
    if not estimators:
        raise ValueError("Random Forest exposes no fitted individual tree estimators")

    tree_predictions = np.asarray(
        [tree.predict(feature_row)[0] for tree in estimators], dtype=np.float64
    )
    if tree_predictions.shape != (len(estimators),) or not np.isfinite(
        tree_predictions
    ).all():
        raise ValueError("Random Forest produced invalid individual-tree predictions")

    final_prediction = np.asarray(forest.predict(feature_row))
    if final_prediction.shape != (1,) or not np.isfinite(final_prediction).all():
        raise ValueError(
            f"Random Forest must produce one finite prediction; got {final_prediction}"
        )
    prediction = float(final_prediction[0])

    tree_mean = float(np.mean(tree_predictions))
    tree_median = float(np.median(tree_predictions))
    tree_std = float(np.std(tree_predictions))
    tree_min = float(np.min(tree_predictions))
    tree_max = float(np.max(tree_predictions))

    intervals = {
        str(int(level * 100)): _interval(prediction, radius)
        for level, radius in ABSOLUTE_RESIDUAL_RADII.items()
    }
    default_interval = intervals[str(int(DEFAULT_INTERVAL_LEVEL * 100))]

    group = _confidence_group(tree_std)
    confidence_score = (
        DISAGREEMENT_GROUP_VALIDATION_COVERAGE[group] * 100.0
    )
    return {
        "prediction": prediction,
        "tree_mean": tree_mean,
        "tree_median": tree_median,
        "tree_std": tree_std,
        "tree_min": tree_min,
        "tree_max": tree_max,
        "uncertainty": default_interval["half_width"],
        "uncertainty_type": "95% held-out absolute-residual interval half-width (pH)",
        "lower_bound": default_interval["lower_bound"],
        "upper_bound": default_interval["upper_bound"],
        "interval_level": DEFAULT_INTERVAL_LEVEL,
        "interval_method": CALIBRATION_METHOD,
        "intervals": intervals,
        "confidence_score_name": DISAGREEMENT_CONFIDENCE_SCORE_NAME,
        "confidence_score": float(confidence_score),
        "confidence_label": _confidence_label(confidence_score),
        "confidence_score_meaning": CONFIDENCE_SCORE_MEANING,
        "confidence_calibration_group": group,
        "confidence_group_tree_std_edges": DISAGREEMENT_TERTILE_EDGES,
        "confidence_group_validation_count": DISAGREEMENT_GROUP_VALIDATION_COUNTS[
            group
        ],
        "confidence_group_validation_coverage": float(confidence_score / 100.0),
        "confidence_group_test_coverage": float(
            DISAGREEMENT_GROUP_TEST_COVERAGE[group]
        ),
        "calibration_sample_count": CALIBRATION_SAMPLE_COUNT,
        "calibration_source": CALIBRATION_SOURCE,
        "calibration_residual_diagnostics": RESIDUAL_DIAGNOSTICS.copy(),
        "interval_empirical_coverage": {
            str(int(level * 100)): {
                split: float(coverage)
                for split, coverage in split_coverage.items()
            }
            for level, split_coverage in INTERVAL_COVERAGE.items()
        },
        "note": (
            "Range and confidence score are model-based estimates derived from "
            "held-out validation performance and Random Forest prediction "
            "variability. They are not a laboratory measurement uncertainty."
        ),
    }
