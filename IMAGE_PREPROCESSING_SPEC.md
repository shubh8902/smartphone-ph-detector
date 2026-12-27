# Authoritative Image-to-pH Preprocessing Specification

This document defines the sole supported inference preprocessing path. The
backend performs decoding and all model preprocessing. The browser must not
resize, normalize, crop, apply EXIF transforms to selected files, or re-encode
selected uploads.

## Selected image upload

1. The browser sends the selected JPEG, PNG, or WebP file bytes unchanged to
   `POST /predict`. It may display a browser preview, but that preview is not
   submitted in place of the selected file.
2. The backend checks the declared MIME type against the actual decoded file
   format, verifies the file can be decoded, enforces the encoded-byte and
   pixel-count limits, and decodes the stored raster with Pillow.
3. **EXIF orientation is not applied.** The stored raster orientation is
   preserved. The source training notebook used
   `tensorflow.keras.utils.load_img(path, target_size=(224, 224),
   color_mode="rgb")`; the installed Keras loader defaults to `nearest` and
   does not apply EXIF transpose. The API deliberately matches this behavior,
   even when an image viewer would display the source in another orientation.
4. Convert the decoded stored raster to RGB. Do not crop, pad, rotate, or
   resample it at this stage.
5. Resize directly to exactly `(width=224, height=224)` using nearest-neighbor
   resampling, matching `load_img` defaults. This is the only model-input
   resize.
6. Convert the RGB pixels to float32 in `[0, 255]`, then create independent
   branch inputs:
   - ResNet50V2: `tensorflow.keras.applications.resnet50.preprocess_input`
     (Caffe mode: RGB-to-BGR channel reversal and ImageNet mean subtraction).
   - MobileNetV2:
     `tensorflow.keras.applications.mobilenet_v2.preprocess_input` (scale
     `[0, 255]` to `[-1, 1]`).
7. Each backbone returns the activation immediately before its final
   `Dense(1)` regression layer. Assert exactly 128 features from each.
8. Concatenate in the trained order:
   `[ResNet50V2 features (128), MobileNetV2 features (128)]`, for exactly 256
   features. Do not scale, normalize, or apply PCA.
9. Pass the 256 features directly to the fitted
   `RandomForestRegressor(n_estimators=300, ...)` artifact. Return its
   continuous pH prediction without internal rounding or clipping.

The single implementation of steps 2–9 is the backend path in
`app/main.py`, `app/preprocessing.py`, and `app/inference.py`.
`app/image_quality.py` only decides suitability and does not transform image
pixels.

## Camera capture representation

The existing browser camera mechanism requests `getUserMedia` with
`facingMode: { ideal: "environment" }` and resolution ideals, then displays the
stream in a `<video playsinline>` element. Capture uses the video's intrinsic
`videoWidth` and `videoHeight` without scaling: `drawImage(video, 0, 0, width,
height)` into an equal-sized canvas, followed by `canvas.toBlob(...,
"image/png")`. The result is a losslessly encoded PNG of the browser-provided
video frame. It has no EXIF orientation metadata; the backend treats its
decoded raster as-is and performs the sole resize to 224×224.

The camera stream is already the browser/device's video representation, not the
camera sensor's raw still-image bytes. It may include ISP, stream-resolution,
orientation, and color conversion performed by the device/browser. The canvas
step does not apply an additional scale or lossy JPEG re-encoding. A physical
camera sensor parity claim requires testing on the target devices.

## Image-quality assessment

Image suitability is evaluated on the decoded RGB source raster before model
preprocessing. Its luminance/sharpness/geometry metrics do not mutate the
image, are not model confidence, and do not feed additional values into the
Random Forest.

## Verified orientation behavior

The source notebook file is not in this checkout. Its recorded Keras
`load_img` operation was verified against the installed Keras implementation:
it uses nearest-neighbor resizing by default and does not apply EXIF
orientation. All five available test JPEGs have orientation metadata; the
reference comparison and API therefore preserve the stored raster in all
cases. `ImageOps.exif_transpose` must not be introduced into the inference
path.
