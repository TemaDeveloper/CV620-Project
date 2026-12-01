"""Batch generator used during training (assignment section 6).

Images are loaded from disk batch by batch instead of all at once, so the
dataset does not need to fit in memory.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from . import config
from .augmentation import random_augment
from .preprocessing import load_image, preprocess


def batch_generator(
    image_paths: np.ndarray,
    steerings: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    training: bool = True,
    seed: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(images, steerings)`` batches forever.

    ``training=True``: samples are drawn at random and augmented.
    ``training=False`` (validation): samples are drawn at random but left
    unaugmented, so validation loss measures performance on real frames.
    """
    rng = np.random.default_rng(seed)
    n = len(image_paths)
    if n == 0:
        raise ValueError("batch_generator received an empty dataset")

    while True:
        images = np.empty((batch_size, *config.INPUT_SHAPE), dtype=np.float32)
        labels = np.empty(batch_size, dtype=np.float32)
        for i, idx in enumerate(rng.integers(0, n, size=batch_size)):
            image = load_image(image_paths[idx])
            steering = float(steerings[idx])
            if training:
                image, steering = random_augment(image, steering, rng)
            images[i] = preprocess(image)
            labels[i] = steering
        yield images, labels
