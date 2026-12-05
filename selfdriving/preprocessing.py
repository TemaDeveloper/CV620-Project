"""Image preprocessing for training and the simulator (project PDF section 5).

The steps, in order:
1. Crop to the road (rows 60 to 135, Figure 6).
2. Change RGB to YUV, the colour format the Nvidia model uses.
3. Blur with a 3 x 3 Gaussian to cut down noise.
4. Resize to 200 x 66, the size the model takes in.
5. Divide by 255 so the pixels are between 0 and 1.

train.py and TestSimulation.py both use preprocess, so the model sees the
same kind of image in training and in the simulator.
"""

import cv2
import numpy as np

from . import config


def load_image(path):
    """Read an image file as RGB, the same format the simulator sends."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_road(image):
    """Keep the road, cut the sky and the hood of the car."""
    return image[config.CROP_TOP:config.CROP_BOTTOM, :, :]


def preprocess(image):
    """Turn a 160 x 320 x 3 RGB image into a 66 x 200 x 3 float32 array."""
    image = crop_road(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image = cv2.GaussianBlur(image, config.GAUSSIAN_KERNEL, 0)
    # Same resize as the given TestSimulation.py (the default setting).
    image = cv2.resize(image, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
    return image.astype(np.float32) / 255.0
