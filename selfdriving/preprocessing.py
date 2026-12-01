"""Image preprocessing shared by training and the simulator (section 5).

Steps, in order:
1. Crop the road area (rows 60..135, Figure 6).
2. Convert RGB -> YUV, the colour space used by the Nvidia model.
3. Gaussian blur (3x3) to smooth out noise.
4. Resize to 200 x 66, the Nvidia model's input size.
5. Normalise pixel values to [0, 1].

Both ``train.py`` and ``TestSimulation.py`` call ``preprocess`` so the model
always sees identically prepared images.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config


def load_image(path: str) -> np.ndarray:
    """Read an image from disk as RGB (the simulator streams RGB frames)."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_road(image: np.ndarray) -> np.ndarray:
    """Keep only the road: drop the sky above and the car bonnet below."""
    return image[config.CROP_TOP : config.CROP_BOTTOM, :, :]


def preprocess(image: np.ndarray) -> np.ndarray:
    """Turn a raw RGB frame (160 x 320 x 3) into a 66 x 200 x 3 float32 array."""
    image = crop_road(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image = cv2.GaussianBlur(image, config.GAUSSIAN_KERNEL, 0)
    # Default (bilinear) interpolation, the same as the instructor's TestSimulation.py.
    image = cv2.resize(image, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
    return image.astype(np.float32) / 255.0
