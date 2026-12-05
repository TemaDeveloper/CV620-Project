"""Quick checks for the data code and the model shape (no simulator needed).

Run with:  python -m pytest -q
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

# conftest.py in the repo root lets us import selfdriving here.
from selfdriving import config
from selfdriving.augmentation import flip, random_augment
from selfdriving.batching import batch_generator
from selfdriving.data import balance_data, load_datasets
from selfdriving.preprocessing import preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def random_frame(seed):
    """A random 160 x 320 RGB frame, the size the simulator sends."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (160, 320, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sim") / "rec")
    script = os.path.join(ROOT, "scripts", "make_synthetic_data.py")
    subprocess.run(
        [sys.executable, script, "--out", out, "--frames", "120"],
        check=True,
    )
    return out


def test_load_resolves_windows_paths(dataset):
    df = load_datasets([dataset])
    assert len(df) == 120
    assert all(os.path.exists(p) for p in df["center"])
    assert df["steering"].between(-1, 1).all()


def test_balance_caps_every_bin():
    steering = [0.0] * 400 + list(np.linspace(-1, 1, 100))
    df = pd.DataFrame({"center": ["x"] * 500, "steering": steering})
    balanced = balance_data(df, samples_per_bin=50)
    counts, _ = np.histogram(balanced["steering"], bins=config.HIST_BINS,
                             range=(-1, 1))
    assert counts.max() <= 50
    # Frames outside the full middle bin (real turns) all stay.
    centre_bin = 1 / config.HIST_BINS
    turning = df["steering"].abs() > centre_bin
    kept_turning = balanced["steering"].abs() > centre_bin
    assert kept_turning.sum() == turning.sum()


def test_preprocess_shape_and_range():
    out = preprocess(random_frame(0))
    assert out.shape == config.INPUT_SHAPE
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_matches_instructor_script():
    """Our preprocess has to give the same image as preProcessing() in the
    given TestSimulation.py, or the model drives on different input."""
    import cv2

    # Copied from the given TestSimulation.py.
    def given_preprocessing(img):
        img = img[60:135, :, :]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.resize(img, (200, 66))
        img = img / 255
        return img

    frame = random_frame(2)
    np.testing.assert_allclose(preprocess(frame),
                               given_preprocessing(frame), atol=1e-6)


def test_flip_reverses_steering():
    frame = np.arange(160 * 320 * 3, dtype=np.uint8).reshape(160, 320, 3)
    flipped, angle = flip(frame, 0.25)
    assert angle == -0.25
    assert np.array_equal(flipped[:, 0], frame[:, -1])


def test_augment_only_changes_some_images():
    rng = np.random.default_rng(1)
    frame = np.full((160, 320, 3), 128, np.uint8)
    frame[:, :160] = 30  # different on each side, so a flip shows up
    untouched = 0
    for _ in range(200):
        image, _ = random_augment(frame, 0.1, rng)
        if np.array_equal(image, frame):
            untouched += 1
    # 5 changes at 50% each, so about 1 in 32 images is left as is.
    assert 0 < untouched < 200


def test_batch_generator_shapes(dataset):
    df = load_datasets([dataset])
    gen = batch_generator(df["center"].to_numpy(),
                          df["steering"].to_numpy(),
                          batch_size=8, training=True, seed=0)
    images, labels = next(gen)
    assert images.shape == (8,) + config.INPUT_SHAPE
    assert labels.shape == (8,)


def test_model_matches_figure_7():
    from selfdriving.model import build_nvidia_model

    model = build_nvidia_model()
    conv_shapes = [tuple(layer.output.shape[1:]) for layer in model.layers
                   if layer.name.startswith("conv2d")]
    assert conv_shapes == [(31, 98, 24), (14, 47, 36), (5, 22, 48),
                           (3, 20, 64), (1, 18, 64)]
    assert model.output_shape == (None, 1)
