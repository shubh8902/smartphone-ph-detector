# Model Runtime Compatibility

## Random Forest artifact provenance

Loading `models/meta_resnet_mobilenet_RandomForest.joblib` under
scikit-learn `1.9.1` emitted `InconsistentVersionWarning` stating that the
serialized `DecisionTreeRegressor` and `RandomForestRegressor` objects came
from scikit-learn `1.6.1`. The model's Python and joblib creation versions are
not recoverable from the available artifact metadata. Do not regenerate or
retrain this artifact.

The deployment dependency is pinned to `scikit-learn==1.6.1`, matching the
recoverable serialization version. A clean isolated Python `3.12.2` environment
with TensorFlow `2.21.0`, Keras `3.15.1`, scikit-learn `1.6.1`, NumPy `2.5.3`,
and joblib `1.6.0` loaded both `.keras` CNN models and the forest without
scikit-learn compatibility warnings. The loaded forest reports 300 estimators
and `n_features_in_ == 256`.

On the same five exact 256-dimensional smoke-image feature rows, predictions
from scikit-learn `1.6.1` and `1.9.1` were identical: maximum and mean absolute
difference were both `0.0` pH. The `1.9.1` load emitted the expected
`InconsistentVersionWarning`, so this five-row check does not make the
unmatched runtime supported. Keep the `1.6.1` pin; do not suppress the warning
or regenerate the artifact.

## CNN format and runtime

The selected deployment files are `models/resnet.keras` and
`models/mobilenet.keras`. Prior artifact inspection found exact architecture
and learned-weight correspondence with their `.h5` copies. The Keras version
recorded in the model archives was `3.13.2` for ResNet and `3.10.0` for
MobileNet. In the isolated tested runtime, TensorFlow `2.21.0` with Keras
`3.15.1` loaded both `.keras` models using `compile=False`; both accepted
`(None, 224, 224, 3)` inputs. Runtime TensorFlow/Keras versions used by the
training notebook are not available because the notebook is not in this
checkout.

## Audited environments

| Environment | Python | TensorFlow | Keras | scikit-learn | NumPy | joblib | Pillow | Assessment |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Current application `.venv` at audit start | 3.14.2 | 2.22.0rc0 | 3.16.0.dev2026100504 | 1.9.1 | 2.5.3 | 1.6.0 | 12.3.0 | CNNs load, but sklearn differs from serialized version; not the supported deployment combination |
| Isolated compatible verification environment | 3.12.2 | 2.21.0 | 3.15.1 | 1.6.1 | 2.5.3 | 1.6.0 | 12.3.0 | Both CNNs and forest load; use for the numerical verification and as the recommended runtime |

The current `.venv` therefore must not be treated as deployment-compatible
merely because it can load and predict. Use Python `3.12` with pinned
TensorFlow `2.21.0` and scikit-learn `1.6.1`. Keras is installed as TensorFlow's
dependency; the pinned dependency resolver selected Keras `3.15.1` in the
verification environment. `joblib` `1.6.0` successfully loaded the forest
under scikit-learn `1.6.1`; its artifact creation version remains unknown.

The Python/TensorFlow/Keras training versions cannot be established without
the original notebook or an environment lockfile. The model artifact metadata
does not justify claiming an exact training-runtime match.
