# Final Image-to-pH Inference Equivalence Report

## Decision

**SAFE TO PROCEED TO FRONTEND**

The five supplied smoke images pass comparison between the established
notebook-style reference path and the production inference path. Production
preserves the stored raster, does not apply EXIF transpose to uploads, matches
the reference resize pixels exactly, produces only negligible CNN feature
differences, and returns identical Random Forest predictions.

This is an inference-equivalence result for the audited reference operation,
not a claim that the original notebook was rerun: the notebook is absent from
this checkout. The Keras `load_img(path, target_size=(224, 224),
color_mode="rgb")` operation recorded in the earlier audit was checked against
the installed Keras loader behavior. The limits of that evidence are retained
here rather than claiming new independent notebook execution.

## Authoritative input and model path

The source raster is decoded by Pillow without applying EXIF orientation,
converted to RGB, and resized directly to `224 x 224` using nearest-neighbor
resampling. ResNet50V2 and MobileNetV2 receive independent application-specific
preprocessed inputs. Their 128-dimensional activations immediately before the
final `Dense(1)` are concatenated in ResNet-then-MobileNet order and supplied
directly to the 300-tree Random Forest (`n_features_in_ == 256`). There is no
additional scaling, PCA, or feature normalization. See
[`IMAGE_PREPROCESSING_SPEC.md`](./IMAGE_PREPROCESSING_SPEC.md) for the full
contract.

## EXIF orientation A/B investigation

All five supplied JPEGs are stored as `4080 x 3060` rasters with EXIF
orientation `6`; EXIF transposition changes their pixel dimensions to
`3060 x 4080`. The Keras loader operation used as the audited reference does
not apply that transform. For each image, stored-raster resizing produced
identical RGB pixels and identical branch input tensors between reference and
production. Applying EXIF transpose instead materially changed both branch
inputs, features, and the forest prediction:

| Image | Stored-raster pH | EXIF-transposed pH | Prediction change | Concatenated-feature max abs change |
|---|---:|---:|---:|---:|
| `1.5.jpg` | 1.510000 | 1.655000 | 0.145000 | 1.188850 |
| `12.0.jpg` | 12.001667 | 11.901667 | 0.100000 | 0.371999 |
| `5.0.jpg` | 5.471667 | 5.723333 | 0.251667 | 1.126530 |
| `7.5.jpg` | 7.496667 | 8.203333 | 0.706667 | 1.866956 |
| `9.5.jpg` | 9.493333 | 11.503333 | 2.010000 | 1.750929 |

Across these five images, the absolute prediction change from EXIF
transposition averaged `0.642667` pH and reached `2.010000` pH. Preserving the
stored raster is therefore necessary for parity with the audited reference.
EXIF orientation is intentionally ignored in the model path; the preview's
visual orientation must not be treated as an instruction to rotate the model
input.

## Five-image reference vs production results

The reference and production both used the stored raster and equivalent
per-image preprocessing. “Feature max difference” is the largest absolute
component difference for that image across the concatenated 256 features.
Reference and production predictions below are unrounded forest outputs.

| Image | Reference pH | Production pH | Absolute Difference | ResNet max feature diff | MobileNet max feature diff | 256-feature max diff | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `1.5.jpg` | 1.5100000000 | 1.5100000000 | 0.0 | 3.576279e-06 | 2.861023e-06 | 3.576279e-06 | PASS |
| `12.0.jpg` | 12.0016666667 | 12.0016666667 | 0.0 | 1.907349e-06 | 1.907349e-06 | 1.907349e-06 | PASS |
| `5.0.jpg` | 5.4716666667 | 5.4716666667 | 0.0 | 2.145767e-06 | 2.592802e-06 | 2.592802e-06 | PASS |
| `7.5.jpg` | 7.4966666667 | 7.4966666667 | 0.0 | 1.192093e-06 | 2.622604e-06 | 2.622604e-06 | PASS |
| `9.5.jpg` | 9.4933333333 | 9.4933333333 | 0.0 | 7.897615e-07 | 1.430511e-06 | 1.430511e-06 | PASS |

Across all five images:

| Comparison | Maximum absolute difference | Mean absolute difference |
|---|---:|---:|
| ResNet50V2 128 features | 3.576279e-06 | 2.530636e-07 |
| MobileNetV2 128 features | 2.861023e-06 | 3.856258e-07 |
| Concatenated 256 features | 3.576279e-06 | 3.193447e-07 |
| Random Forest prediction | 0.0 pH | 0.0 pH |

The ResNet and MobileNet preprocessed input tensors each had maximum and mean
absolute difference `0.0` between reference and production for all five
images. The RGB resize pixels also matched exactly. CNN feature differences
are at the few-micro-unit level, consistent with floating-point execution
order; the downstream forest predictions are numerically identical.

## Browser and camera input boundary

- Desktop/file selection submits the selected JPEG, PNG, or WebP `File`
  directly in `FormData`; the browser does not resize, normalize, crop, rotate,
  or re-encode that upload. Backend decoding and model preprocessing remain the
  single authoritative ML preprocessing path.
- Camera requests use `getUserMedia` with environment-facing preference. A
  capture uses the video's intrinsic `videoWidth` and `videoHeight`, draws the
  displayed frame at those same dimensions, and encodes PNG. A browser
  simulation of a `640 x 480` stream verified that the captured PNG decoded to
  the same dimensions and pixel values as its capture canvas (maximum and mean
  channel difference `0`). Thus PNG encoding adds no pixel difference after
  the frame reaches the canvas.
- The camera stream itself is browser/device video, not sensor-original still
  bytes; device ISP and stream color/orientation conversions are outside this
  encode/decode comparison. No physical phone/tablet camera was available for
  hardware-specific comparison. This does not alter the selected-file
  equivalence result.

## scikit-learn and numerical compatibility

The artifact reports scikit-learn `1.6.1` provenance when loaded with `1.9.1`,
which emits `InconsistentVersionWarning`. The supported deployment pin remains
`scikit-learn==1.6.1`; in Python `3.12.2`, TensorFlow `2.21.0`, Keras `3.15.1`,
NumPy `2.5.3`, joblib `1.6.0`, and Pillow `12.3.0`, both CNNs and the forest
loaded without that compatibility warning. On the same five audited 256-value
feature rows, scikit-learn `1.6.1` and `1.9.1` returned identical predictions
(maximum and mean difference `0.0` pH). This limited comparison is evidence,
not a reason to use the warning-producing, unpinned runtime. See
[`MODEL_COMPATIBILITY.md`](./MODEL_COMPATIBILITY.md).

## Verification limits and final gate

The five images are smoke tests only and are not a generalization or
performance evaluation. The report does not establish physical camera parity
on every listed device, nor does it claim direct execution of an unavailable
training notebook. It establishes equivalence to the audited Keras loader
reference operation and validates the production code against that operation
for all five available images.

All nine numerical gate conditions passed: preprocessing behavior and stored
raster orientation are established; selected uploads are not browser-
preprocessed; the deployment scikit-learn version is pinned to the artifact's
recoverable version; all five predictions match exactly; and the ResNet,
MobileNet, concatenated features, and forest predictions meet the stated
numerical comparison. **SAFE TO PROCEED TO FRONTEND** means the input-to-model
equivalence gate is satisfied; it is not authorization to deploy or a claim of
cross-device hardware validation.
