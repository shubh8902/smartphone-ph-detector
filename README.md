---
title: SmartPH
emoji: 🧪
colorFrom: green
colorTo: blue
---

# SmartPH

A Streamlit application that estimates pH from an image of an indicator strip.
Smart sensing. Smarter chemistry.
The application uses a ResNet50V2 + MobileNetV2 feature ensemble and a Random
Forest regression model. Model artifacts are loaded from the local `models/`
directory when explicitly configured, or downloaded server-side from the
private Hugging Face model repository.

## Run locally

Use Python 3.12 with the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

When the three model files are present in `models/`, Streamlit uses them
automatically. Otherwise, configure `MODEL_REPO_ID`, `MODEL_REVISION`, and
`HF_TOKEN` so the application can download the models from Hugging Face.

## Streamlit Community Cloud

Deploy `streamlit_app.py` from the GitHub repository and select Python 3.12 in
Community Cloud's advanced settings. Add these values in the app's **Secrets**
field:

```toml
HF_TOKEN = "your-read-only-huggingface-token"
MODEL_REPO_ID = "shubhamy8902/smartphone-ph-detector-models"
MODEL_REVISION = "the-40-character-model-commit-hash"
```

The private model repository must contain:

- `resnet.keras`
- `mobilenet.keras`
- `meta_resnet_mobilenet_RandomForest.joblib`

Never commit the Hugging Face token or model artifacts to this repository.
Community Cloud installs Python dependencies from `requirements.txt` and the
Linux package in `packages.txt`.

## Pinned deployment environment

| Dependency | Version |
|---|---:|
| Python | 3.12 |
| Streamlit | 1.52.2 |
| Pillow | 12.3.0 |
| NumPy | 2.5.3 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| scikit-learn | 1.6.1 |
| joblib | 1.6.0 |
| huggingface-hub | 1.33.0 |

## Docker alternative

The Streamlit Docker configuration is retained for non-Community-Cloud
deployments:

```powershell
docker build -f Dockerfile.streamlit -t smartphone-ph-detector-streamlit .
docker run --rm -p 8501:8501 `
  -e HF_TOKEN `
  -e MODEL_REPO_ID `
  -e MODEL_REVISION `
  smartphone-ph-detector-streamlit
```

## Inference behavior

The pipeline validates JPEG, PNG, and WebP files, limits uploads to 10 MB and
decoded images to 40 megapixels, converts images to RGB, and resizes them to
224×224 using nearest-neighbor resampling. ResNet50V2 and MobileNetV2 receive
their respective preprocessing, produce 128 features each, and pass their
256-feature concatenation to the 300-tree Random Forest.

Image suitability checks, held-out uncertainty calibration, model compatibility,
and inference-equivalence details are documented in:

- [MODEL_PIPELINE.md](./MODEL_PIPELINE.md)
- [IMAGE_PREPROCESSING_SPEC.md](./IMAGE_PREPROCESSING_SPEC.md)
- [MODEL_COMPATIBILITY.md](./MODEL_COMPATIBILITY.md)
- [FINAL_INFERENCE_EQUIVALENCE_REPORT.md](./FINAL_INFERENCE_EQUIVALENCE_REPORT.md)
