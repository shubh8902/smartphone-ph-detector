"""Notebook-compatible image decoding and backbone preprocessing."""

from __future__ import annotations

from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import TypeAlias

import numpy as np
from PIL import Image

ImageInput: TypeAlias = (
    Image.Image | np.ndarray | str | PathLike[str] | bytes | bytearray | memoryview
)

IMAGE_SIZE = (224, 224)


def prepare_rgb_image(image: ImageInput) -> Image.Image:
    """Return an RGB image resized with the notebook's Keras default (nearest)."""
    if isinstance(image, Image.Image):
        source = image
    elif isinstance(image, np.ndarray):
        source = Image.fromarray(image)
    elif isinstance(image, (str, PathLike)):
        with Image.open(Path(image)) as opened:
            source = opened.convert("RGB")
    elif isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(image))) as opened:
            source = opened.convert("RGB")
    else:
        raise TypeError(
            "image must be a PIL image, NumPy image array, image path, or encoded image bytes"
        )

    rgb_image = source.convert("RGB")
    return rgb_image.resize(IMAGE_SIZE, resample=Image.Resampling.NEAREST)


def preprocess_resnet_image(rgb_image: Image.Image) -> np.ndarray:
    """Create the batch input using ResNet50V2's Caffe-mode preprocessing."""
    from tensorflow.keras.applications.resnet50 import preprocess_input

    pixels = np.asarray(rgb_image, dtype=np.float32)[np.newaxis, ...].copy()
    return preprocess_input(pixels)


def preprocess_mobilenet_image(rgb_image: Image.Image) -> np.ndarray:
    """Create the batch input using MobileNetV2's [-1, 1] preprocessing."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    pixels = np.asarray(rgb_image, dtype=np.float32)[np.newaxis, ...].copy()
    return preprocess_input(pixels)
