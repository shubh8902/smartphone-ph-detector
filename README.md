---
title: Smartphone pH Detector
emoji: 🧪
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Smartphone pH Detector

A self-contained FastAPI web application for estimating pH from an image of
an indicator strip. FastAPI serves the frontend and prediction API from the
same process. Inference uses the validated ResNet50V2 + MobileNetV2 feature
ensemble and Random Forest artifacts downloaded server-side from a private
Hugging Face model repository.

## Hugging Face Spaces

The public Space contains only the application and frontend. Store exactly
these production artifacts in the private model repository
`shubhamy8902/smartphone-ph-detector-models`:

- `resnet.keras`
- `mobilenet.keras`
- `meta_resnet_mobilenet_RandomForest.joblib`

Configure the public Docker Space with a server-side, read-only Hugging Face
credential scoped to that private repository. The application never sends
this credential to the browser or returns it from the API. `MODEL_REPO_ID`
must be set to the repository above; other repository IDs are rejected. Set
the non-secret `MODEL_REVISION` variable to the model
repository's 40-character immutable commit hash. The application rejects
mutable branches and tags so artifact updates cannot silently change the
running model. No model artifacts are copied into the public Docker image.

## Run locally with Docker

From the repository root, with Docker Engine running and a read-only
Hugging Face credential supplied through a secure local secret manager:

```bash
docker build -t smartphone-ph-detector .
docker run --rm -p 7860:7860 `
  -e MODEL_REPO_ID=shubhamy8902/smartphone-ph-detector-models `
  -e MODEL_REVISION `
  smartphone-ph-detector
```

Never place the credential in this repository, a committed `.env`, a
Dockerfile, or a command-line literal. The model bundle is downloaded and
validated once during FastAPI startup; startup fails clearly if the
credential is missing or any artifact cannot be downloaded/loaded. Startup
also verifies that the selected repository revision is private. The
container health check polls `GET /health`; readiness becomes true only after
all three artifacts load. Open `http://localhost:7860/` for the web
interface.

Verify the API:

```bash
curl -f http://localhost:7860/
curl -f http://localhost:7860/health
curl -f -X POST http://localhost:7860/predict \
  -F "file=@testing_images/7.5.jpg"
```

The prediction endpoint accepts JPEG, PNG, or WebP uploads up to 10 MiB and
limits decoded images to 40 megapixels. Images are not saved. The browser
submits selected files without resizing or re-encoding; the backend performs
the authoritative RGB conversion, 224×224 resize, backbone-specific
preprocessing, feature extraction, and prediction. See
[IMAGE_PREPROCESSING_SPEC.md](./IMAGE_PREPROCESSING_SPEC.md).

The displayed prediction range and prediction-confidence quality score are
based on held-out validation evidence; they are not laboratory uncertainty or
per-image probability. Image suitability checks are separate from model
confidence. See [MODEL_COMPATIBILITY.md](./MODEL_COMPATIBILITY.md) for the
tested Python and model-runtime versions.
