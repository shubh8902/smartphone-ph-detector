# Production Model Pipeline Audit

## Scope and source of truth

The authoritative inference and ensemble-training reference is
`ensemble_ablation_ph_prediction (1).ipynb`. The notebook uses TensorFlow/Keras
to load full CNN regressors, creates feature extractors from the input tensor of
the final one-unit `Dense` layer, and trains a scikit-learn meta-regressor over
the extracted features.

The authoritative inference-input contract, including EXIF and browser/camera
handling, is [IMAGE_PREPROCESSING_SPEC.md](./IMAGE_PREPROCESSING_SPEC.md).
Runtime artifact compatibility is recorded in
[MODEL_COMPATIBILITY.md](./MODEL_COMPATIBILITY.md).

The selected production combination is ResNet50V2 + MobileNetV2 + Random
Forest. The test metrics recorded by the notebook are MAE `0.3540`, RMSE
`0.5263`, and R² `0.9807` (reported approximately as `0.354`, `0.526`, and
`0.981`). These are notebook results, not a fresh evaluation of this checkout's
five `testing_images`.

## Inference pipeline

### Image decoding, resizing, and color

For each source image, the notebook calls Keras `load_img` with
`target_size=(224, 224)` and `color_mode="rgb"`, then converts it using
`img_to_array`. The result is a channels-last RGB float array (`224 × 224 × 3`,
normally `float32`, with decoded pixel values in the 0–255 range). The
`load_img` call does not specify an interpolation mode; Keras' default is
`nearest`. No additional image normalization, standardization, crop, or
orientation correction is applied in this step.

Each resized RGB image is preprocessed separately for the two CNNs:

* **ResNet50V2:** call `tensorflow.keras.applications.resnet50.preprocess_input`
  on the RGB array. Its default Caffe mode reverses RGB to BGR and subtracts
  ImageNet channel means; it does not scale the image to `[0, 1]`.
* **MobileNetV2:** call
  `tensorflow.keras.applications.mobilenet_v2.preprocess_input` on the RGB
  array. It scales input pixels from `[0, 255]` to `[-1, 1]` (`x / 127.5 - 1`).

There is no shared preprocessed tensor between branches: each backbone receives
its own backbone-specific transformed image.

### CNN feature extraction

The notebook finds the final `Dense` layer with exactly one unit (the scalar
regression head) and constructs a Keras `Model` whose output is
`head_layer.input`. This is the activation immediately before the final
`Dense(1)` head, rather than the scalar output of the CNN regressor. A dummy
forward pass in the notebook verifies a feature width of 128 for each selected
backbone. The repository `.keras` model configurations also show the 128-unit
ReLU layer immediately before the one-unit linear regression head.

* ResNet50V2 produces a 128-element feature vector.
* MobileNetV2 produces a 128-element feature vector.

The feature vectors are the CNN outputs as-is. There is no scaler, PCA, or
additional normalization.

### Concatenation and meta-learner

The notebook's combination key order is inherited from its `BACKBONES`
definition. For the selected pair, it concatenates features on axis 1 in this
exact order:

```text
[ResNet50V2 128 features, MobileNetV2 128 features]
```

The resulting row vector has shape `(256,)`; a batch has shape `(N, 256)`.
Order is material: the Random Forest was fitted against this feature order.
Do not reverse or otherwise rearrange the two blocks.

The selected meta-learner is a scikit-learn `RandomForestRegressor` configured
in the notebook as:

```python
RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    n_jobs=-1,
    random_state=42,
)
```

The notebook fits the forest directly on concatenated CNN features and pH
labels. It does not fit a scaler or dimensionality-reduction transform.

### Output definition

The output is the Random Forest's scalar continuous regression prediction of
pH, as returned by `predict` for each image. It is not a probability,
confidence, or uncertainty estimate. The notebook applies no post-prediction
rounding or clipping; downstream code should not add either unless a separate
product requirement explicitly defines that behavior.

## Deployment artifacts in this repository

Use this mapping for the current repository filenames:

| Pipeline role | Candidate deployment file | Notes |
|---|---|---|
| ResNet50V2 CNN regressor / feature extractor | `models/resnet.keras` | Preferred Keras format for deployment; notebook's source model filename was `Resnet_final.keras`. |
| MobileNetV2 CNN regressor / feature extractor | `models/mobilenet.keras` | Preferred Keras format for deployment; notebook's source model filename was `mobilenetv2.keras`. |
| Fitted Random Forest meta-learner | `models/meta_resnet_mobilenet_RandomForest.joblib` | Filename matches the selected pair and meta-learner saved by the notebook. |
| Legacy-format ResNet50V2 duplicate | `models/resnet.h5` | CNN weights/configuration checked against `resnet.keras`; see equivalence findings below. |
| Legacy-format MobileNetV2 duplicate | `models/mobilenet.h5` | CNN weights/configuration checked against `mobilenet.keras`; see equivalence findings below. |

The `.keras` pair is the recommended deployment choice because it is the
current Keras native model format and matches the notebook's `.keras` loading
workflow. Keep the HDF5 files as alternate/legacy copies unless deployment
testing establishes a need to use them. The repository filenames do not match
the notebook's original CNN filenames, so the mapping above is by backbone and
has been checked against model architecture and weights, not by filename alone.

## `.keras` versus `.h5` equivalence audit

The two file formats have different bytes and containers, so file hashes are
not expected to match. For each CNN pair, this audit compared:

1. The configured layer names and classes, model inputs/outputs, relevant layer
   configuration, and graph connections, ignoring format-specific serialization
   metadata (`module`, `registered_name`, build metadata, and shared-object IDs).
2. Every stored model-weight tensor, matching tensors by corresponding layer
   and shape.

Results:

| Pair | Semantic architecture/graph match | Stored model-weight tensors matched exactly | Conclusion |
|---|---:|---:|---|
| `resnet.keras` / `resnet.h5` | Yes | 216 | Equivalent CNN model state |
| `mobilenet.keras` / `mobilenet.h5` | Yes | 228 | Equivalent CNN model state |

This establishes equivalence of the saved model configurations and learned
model weights. It is not a runtime prediction comparison: TensorFlow/Keras was
not installed in the audit environment, so neither format was loaded for an
inference parity test.

## Compatibility and deployment cautions

* `.keras` is the native Keras archive format. HDF5 `.h5` full-model files are a
  legacy format; current Keras supports them, but compatibility can vary with
  TensorFlow/Keras versions and custom objects. The notebook uses
  `load_model(..., compile=False)`, which avoids restoring a training compile
  configuration and is appropriate for inference.
* The repository's `.keras` archives were saved with Keras 3.13.2 (ResNet) and
  Keras 3.10.0 (MobileNet); their `.h5` counterparts record the matching Keras
  versions. A deployment runtime should be tested against both saved models
  using a pinned TensorFlow/Keras stack.
* The Random Forest is serialized with `joblib`/pickle. It requires a compatible
  Python and scikit-learn environment; the training Python and joblib versions
  are not recorded in the available artifacts. Treat the file
  as trusted, version-coupled model data and load only this repository's
  artifact.
  During the inference smoke test, the artifact emitted scikit-learn
  `InconsistentVersionWarning`: it was saved with scikit-learn `1.6.1` and was
  loaded under `1.9.1`. The prediction path completed, but this version mismatch
  is addressed by pinning scikit-learn `1.6.1` in `requirements.txt`. The
  compatible model-load verification and runtime recommendation are in
  [MODEL_COMPATIBILITY.md](./MODEL_COMPATIBILITY.md).
* Before serving traffic, verify that both feature extractors emit width 128,
  the concatenated batch has width 256 in ResNet-then-MobileNet order, and the
  loaded forest reports `n_features_in_ == 256`. Also perform a real inference
  smoke test using the pinned deployment environment.
* The five files in `testing_images` are useful smoke-test inputs whose names
  encode known pH values, but they are not the 486-image notebook test split
  underlying the reported metrics and should not be used to reproduce the
  notebook scores.

## Uncertainty and prediction-quality reporting

`app/uncertainty.py` reports Random Forest tree disagreement separately from
residual-based uncertainty. For one image it returns the final forest
prediction, mean/median/standard deviation/minimum/maximum of its 300
individual tree predictions, a validation-calibrated interval, and a
`prediction confidence score`. The standard deviation is the population
standard deviation across trees; it measures ensemble disagreement, not
prediction error.

### Held-out residual calibration

The notebook's `best_validation_predictions.csv` contains 486 validation
observations. Its `Actual_pH` and `Predicted_pH` values were compared with
predictions from the repository's serialized Random Forest applied to the
notebook's cached ResNet-then-MobileNet validation features; the maximum
absolute difference was `0.0`. Residuals are defined as
`Actual_pH - Predicted_pH`.

| Residual statistic | Validation (n=486) | Test (n=486) |
|---|---:|---:|
| MAE | 0.4273 pH | 0.3540 pH |
| RMSE | 0.6421 pH | 0.5263 pH |
| Mean residual (bias) | -0.0095 pH | -0.0556 pH |
| Sample residual standard deviation | 0.6427 pH | 0.5239 pH |
| Median absolute error | 0.3342 pH | 0.2733 pH |
| 90th percentile absolute error | 0.9867 pH | 0.8275 pH |
| 95th percentile absolute error | 1.2604 pH | 1.0063 pH |
| Maximum absolute error | 5.5733 pH | 2.9633 pH |

The validation residuals are strongly non-normal: skewness `-1.312`, excess
kurtosis `12.416`, and Shapiro-Wilk `p = 2.11e-17` (`n = 486`). The test
residuals are also inconsistent with normality (skewness `-0.558`, excess
kurtosis `3.860`, Shapiro-Wilk `p = 1.32e-13`). A normal-based interval is
therefore not used. In particular, using a multiple of the residual standard
deviation would underrepresent the observed asymmetric, heavy-tailed errors.

The default interval is a symmetric 95% split-conformal interval centered on
the forest prediction. Its radius is the finite-sample corrected order
statistic of the 486 validation absolute residuals:
`ceil((n + 1) * 0.95) = 463`, giving a half-width of `1.33 pH`. The function
also returns 80% and 90% nominal intervals with radii `0.585` and `0.990 pH`.

| Nominal interval | Radius (pH) | Validation coverage | Notebook test coverage |
|---|---:|---:|---:|
| 80% | 0.585 | 390/486 = 80.25% | 410/486 = 84.36% |
| 90% | 0.990 | 439/486 = 90.33% | 456/486 = 93.83% |
| 95% | 1.330 | 463/486 = 95.27% | 470/486 = 96.71% |

Under exchangeability, the split-conformal interval targets marginal
validation coverage; it does not mean there is a 95% probability that an
individual image's true pH is inside its interval. Test coverage is descriptive:
the notebook selected the ensemble by comparing test-set MAE, so that test
split is not an untouched, post-selection evaluation set.

### Prediction confidence score

The validation feature cache was also passed through all forest trees to pair
tree disagreement with held-out absolute residuals. Spearman correlation
between tree standard deviation and absolute residual was weak on validation
(`rho = 0.169`) and modest on test (`rho = 0.269`). The application therefore
does not use tree standard deviation as the prediction interval width.

For a compact, per-image quality indicator, the implementation assigns tree
standard deviation to one of three validation-defined tertiles
(`<= 0.1390530152`, `<= 0.2390025569`, or greater), and reports the percentage of
validation examples in that tertile that fell inside the global 95% interval.
The resulting group scores are `96.30`, `93.83`, and `95.68` out of 100. The
corresponding test-split coverages were `96.41%`, `96.60%`, and `97.22%`.
Labels are High at a historical score of at least 95, Moderate at 90–under 95,
and Low below 90.

This explicitly named `prediction confidence score` is a group-level empirical
coverage/quality score, not a calibrated per-image probability and not a
confidence interval for an individual prediction. The application also
returns the sample count, score explanation, and validation/test group
coverage. Report the user-facing note that the range and score are model-based
estimates from held-out validation performance and forest variability, not a
laboratory measurement uncertainty.
