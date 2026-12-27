# Inference Equivalence Audit

> **Historical checkpoint:** this report records the prior state before the
> EXIF and browser-upload fixes. Its former deployment-blocker conclusion is
> superseded by [FINAL_INFERENCE_EQUIVALENCE_REPORT.md](./FINAL_INFERENCE_EQUIVALENCE_REPORT.md),
> which documents the corrected pipeline and all-five-image re-audit.

## Executive finding

**Status: not cleared for deployment as an end-to-end notebook-equivalent
pipeline.**

`app/inference.py` and the audited notebook operations are numerically
identical when they receive the same stored-raster image pixels. In a
three-image comparison, every compared image tensor, backbone input tensor,
128-element feature vector, concatenated 256-element vector, and Random Forest
prediction had zero difference.

However, the actual upload path changes image pixels before calling inference:
the API applies EXIF orientation, while the notebook's recorded
`load_img(..., target_size=(224, 224), color_mode="rgb")` operation does not.
All three audited source images carry EXIF orientation 6. This creates large
input and feature differences and changes predictions. The browser also
resizes/re-encodes large images before upload, creating another divergence from
the notebook's direct source-image resize.

The notebook file itself and its per-image prediction export are not present in
the current repository. Therefore this audit reconstructs its reference path
from the notebook operations recorded in [MODEL_PIPELINE.md](./MODEL_PIPELINE.md);
it does not execute the original notebook file.

## Compared artifacts and execution

- Reference operation: Keras `load_img` at 224×224 RGB (default nearest
  interpolation), `img_to_array`, ResNet50 and MobileNetV2
  `preprocess_input`, feature-model output at the final `Dense(1)` layer's
  input, concatenate `[ResNet50V2, MobileNetV2]`, then forest `predict`.
- Production implementation: preprocessing helpers and feature-extractor
  construction used by [app/preprocessing.py](./app/preprocessing.py),
  [app/model_loader.py](./app/model_loader.py), and
  [app/inference.py](./app/inference.py).
- CNN artifacts: `models/resnet.keras` and `models/mobilenet.keras`.
- Forest artifact: `models/meta_resnet_mobilenet_RandomForest.joblib`
  (`n_features_in_ = 256`).
- Compared images: `1.5.jpg`, `7.5.jpg`, and `12.0.jpg`.
- Runtime: TensorFlow `2.22.0-rc0`, Keras `3.16.0.dev2026100504`, scikit-learn
  `1.9.1`.
- The model files were loaded once; corresponding notebook-reference and
  production feature graphs were built from those same saved `.keras` CNNs.
  Feature evaluation was batched for this numerical comparison.

For tensor/vector comparisons, relative difference is
`100 × mean(abs(reference - production)) / mean(abs(reference))`. For
predictions, relative difference is `100 × abs(reference - production) /
abs(reference)`.

## Same stored-raster input: notebook reference vs inference implementation

The three images have raw raster dimensions 4080×3060. When both paths use the
same stored raster without EXIF transposition, the comparison is exact:

| Image | ResNet input (max / mean / relative) | ResNet 128 features (max / mean / relative) | MobileNet input (max / mean / relative) | MobileNet 128 features (max / mean / relative) | 256 features (max / mean / relative) | RF notebook / production | RF absolute / relative difference |
|---|---|---|---|---|---|---:|---:|
| 1.5.jpg | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 1.510000 / 1.510000 | 0 / 0% |
| 7.5.jpg | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 7.496667 / 7.496667 | 0 / 0% |
| 12.0.jpg | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 12.001667 / 12.001667 | 0 / 0% |

RGB resize tensors also matched exactly (max absolute difference 0). This rules
out an incorrect branch preprocessing function, wrong feature layer, feature
order, extra normalization, rounding, or CNN model-file mismatch as the cause
of the observed upload-path discrepancy for these inputs.

## Actual API EXIF path vs notebook

The API calls `ImageOps.exif_transpose` in `app/main.py` before the inference
function. The notebook's recorded input path does not. All three tested JPEGs
have EXIF orientation `6` (rotate 90° clockwise for display). Relative tensor
differences below use the notebook tensor as the reference. Feature and
prediction comparisons are against the actual API-oriented image path.

| Image | ResNet input max / mean / relative | ResNet features max / mean / relative | MobileNet input max / mean / relative | MobileNet features max / mean / relative | Concatenated features max / mean / relative | Notebook RF | API RF | Prediction difference (absolute / relative) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5.jpg | 111 / 9.325866 / 21.16% | 1.188850 / 0.093596 / 35.22% | 0.870588 / 0.073144 / 29.16% | 0.834202 / 0.048118 / 25.17% | 1.188850 / 0.070857 / 31.01% | 1.510000 | 1.655000 | 0.145000 / 9.60% |
| 7.5.jpg | 113 / 9.266994 / 21.38% | 0.411886 / 0.082817 / 8.57% | 0.886275 / 0.072682 / 29.52% | 1.866958 / 0.427234 / 50.00% | 1.866958 / 0.255026 / 28.01% | 7.496667 | 8.203333 | 0.706667 / 9.43% |
| 12.0.jpg | 126 / 8.859030 / 20.58% | 0.287387 / 0.071984 / 4.31% | 0.988235 / 0.069483 / 28.69% | 0.372001 / 0.064380 / 4.63% | 0.372001 / 0.068182 / 4.46% | 12.001667 | 11.901667 | 0.100000 / 0.83% |

These are not floating-point or Keras-version tolerances. They are material
input changes caused by image orientation, propagated through the features and
forest.

## Other compatibility findings

- The deployed loader uses the `.keras` files. Prior artifact inspection found
  the `.keras` and `.h5` pairs have matching architecture and stored weights;
  this run did not repeat a runtime `.h5` parity check.
- Loading the forest emitted scikit-learn `InconsistentVersionWarning`: the
  artifact was saved with scikit-learn `1.6.1`, while this audit used `1.9.1`.
  Both comparison branches used the exact same loaded forest object, so the
  version warning cannot explain their zero-difference same-raster result.
  It remains a deployment risk and should be resolved by using the saved
  artifact's compatible scikit-learn version.
- Client-side resize/re-encoding is also outside the notebook's preprocessing
  contract. The frontend currently reduces images whose longest edge exceeds
  2560 px before upload. In the prior five-image smoke run, browser-prepared
  and original-upload predictions differed by up to `0.278333 pH`. That
  smoke-run difference is not an equivalence tolerance or a model-performance
  estimate.

## Required action before deployment

The model inference stages match the notebook when given identical pixels, but
the current end-to-end application does not guarantee identical pixels.
Resolve the preprocessing policy explicitly:

1. For strict parity, send the original raster to the server and reproduce the
   notebook's orientation behavior before its 224×224 resize; or
2. Keep EXIF-aware orientation and client-side resizing as product behavior,
   then obtain approval that production inference intentionally differs from
   the notebook and validate that exact path on an appropriate held-out set.

Do not claim full inference equivalence or proceed to deployment until this
policy is resolved and the original notebook/runtime or its authoritative
per-image reference outputs are available for a direct re-run. No model files
were changed and no retraining was performed for this audit.
