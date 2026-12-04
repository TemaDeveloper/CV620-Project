"""Batch generator for training (project PDF section 6).

It loads the images from disk one batch at a time, so the whole dataset
doesn't have to fit in memory.
"""

import numpy as np

from . import config
from .augmentation import random_augment
from .preprocessing import load_image, preprocess


def batch_generator(image_paths, steerings, batch_size=config.BATCH_SIZE,
                    training=True, seed=None):
    """Keep giving (images, steerings) batches.

    Each batch is a random pick of frames. With training=True the frames get
    augmented. With training=False (validation) they're left as they are, so
    the validation loss shows how the model does on real frames.
    """
    rng = np.random.default_rng(seed)
    n = len(image_paths)
    if n == 0:
        raise ValueError("batch_generator got an empty dataset")

    while True:
        images = []
        labels = []
        picks = rng.integers(0, n, size=batch_size)
        for i in picks:
            image = load_image(image_paths[i])
            steering = float(steerings[i])
            if training:
                image, steering = random_augment(image, steering, rng)
            images.append(preprocess(image))
            labels.append(steering)
        yield np.array(images), np.array(labels, dtype=np.float32)
