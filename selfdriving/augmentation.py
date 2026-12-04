"""Random changes to training images (project PDF section 4).

Each change has a config.AUGMENT_PROBABILITY chance of being used, so an
image can get none, some or all of them. Only training images get changed.
Validation images and simulator images are left as they are.

The images here are RGB uint8 arrays read from disk, before preprocessing.
"""

import cv2
import numpy as np

from . import config


def _affine(image, matrix):
    h, w = image.shape[:2]
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def pan(image, rng, max_shift=0.1):
    """Move the image by up to 10% of its width and height."""
    h, w = image.shape[:2]
    tx = rng.uniform(-max_shift, max_shift) * w
    ty = rng.uniform(-max_shift, max_shift) * h
    return _affine(image, np.float32([[1, 0, tx], [0, 1, ty]]))


def zoom(image, rng, max_zoom=1.3):
    """Zoom into the middle of the image, up to 1.3 times."""
    h, w = image.shape[:2]
    scale = rng.uniform(1.0, max_zoom)
    return _affine(image, cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale))


def rotate(image, rng, max_degrees=5.0):
    """Turn the image a few degrees, small enough that the angle still fits."""
    h, w = image.shape[:2]
    angle = rng.uniform(-max_degrees, max_degrees)
    return _affine(image, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0))


def adjust_brightness(image, rng, low=0.4, high=1.2):
    """Make the image darker or brighter, like shade or sun on the road."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(low, high), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def flip(image, steering):
    """Mirror the image left to right, and flip the steering angle too."""
    return cv2.flip(image, 1), -steering


def random_augment(image, steering, rng,
                   probability=config.AUGMENT_PROBABILITY):
    """Use each change with the given chance.

    Returns the image and its steering angle. The angle only changes when
    the image gets flipped.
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
