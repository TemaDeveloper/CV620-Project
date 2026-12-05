"""Random data augmentation for training images (assignment section 4).

Every transform is applied independently with probability
``config.AUGMENT_PROBABILITY``, so each training image may get none, some or
all of them. Augmentation is only ever used on the training split; validation
and simulator images are never augmented.

Images here are RGB uint8 arrays straight from disk (before preprocessing).
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config


def _affine(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def pan(
    image: np.ndarray, rng: np.random.Generator, max_shift: float = 0.1
) -> np.ndarray:
    """Shift the image by up to ``max_shift`` of its width/height."""
    h, w = image.shape[:2]
    tx = rng.uniform(-max_shift, max_shift) * w
    ty = rng.uniform(-max_shift, max_shift) * h
    return _affine(image, np.float32([[1, 0, tx], [0, 1, ty]]))


def zoom(
    image: np.ndarray, rng: np.random.Generator, max_zoom: float = 1.3
) -> np.ndarray:
    """Zoom into the image centre by a factor between 1 and ``max_zoom``."""
    h, w = image.shape[:2]
    scale = rng.uniform(1.0, max_zoom)
    return _affine(image, cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale))


def rotate(
    image: np.ndarray, rng: np.random.Generator, max_degrees: float = 5.0
) -> np.ndarray:
    """Rotate by a small angle; small enough that the label stays valid."""
    h, w = image.shape[:2]
    angle = rng.uniform(-max_degrees, max_degrees)
    return _affine(image, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0))


def adjust_brightness(
    image: np.ndarray,
    rng: np.random.Generator,
    low: float = 0.4,
    high: float = 1.2,
) -> np.ndarray:
    """Scale brightness (HSV value channel) to simulate shade and sunlight."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(low, high), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def flip(image: np.ndarray, steering: float) -> tuple[np.ndarray, float]:
    """Mirror left-right. The steering angle must be reversed too."""
    return cv2.flip(image, 1), -steering


def random_augment(
    image: np.ndarray,
    steering: float,
    rng: np.random.Generator,
    probability: float = config.AUGMENT_PROBABILITY,
) -> tuple[np.ndarray, float]:
    """Apply each augmentation independently with ``probability``.

    Returns the (possibly) changed image and its matching steering angle.
    """
    if rng.random() < probability:
        image = pan(image, rng)
    if rng.random() < probability:
        image = zoom(image, rng)
    if rng.random() < probability:
        image = rotate(image, rng)
    if rng.random() < probability:
        image = adjust_brightness(image, rng)
    if rng.random() < probability:
        image, steering = flip(image, steering)
    return image, steering
