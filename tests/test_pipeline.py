"""Fast checks for the data pipeline and model shape (no simulator needed).

Run with:  python -m pytest -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The repo root is on sys.path thanks to the root-level conftest.py.
from selfdriving import config
from selfdriving.augmentation import flip, random_augment
from selfdriving.batching import batch_generator
from selfdriving.data import balance_data, load_datasets
from selfdriving.preprocessing import preprocess

ROOT = Path(__file__).resolve().parents[1]


def random_frame(seed: int) -> np.ndarray:
    """A random 160x320 RGB frame, the size the simulator sends."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (160, 320, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sim") / "rec"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_synthetic_data.py"),
         "--out", str(out), "--frames", "120"],
        check=True,
    )
    return out


def test_load_resolves_windows_paths(dataset):
    df = load_datasets([str(dataset)])
    assert len(df) == 120
    assert all(Path(p).exists() for p in df["center"])
    assert df["steering"].between(-1, 1).all()


def test_balance_caps_every_bin():
    steering = [0.0] * 400 + list(np.linspace(-1, 1, 100))
    df = pd.DataFrame({"center": ["x"] * 500, "steering": steering})
    balanced = balance_data(df, samples_per_bin=50)
    counts, _ = np.histogram(balanced["steering"], bins=config.HIST_BINS,
                             range=(-1, 1))
    assert counts.max() <= 50
    # Frames outside the over-full centre bin (real turns) are all kept.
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
    """Our preprocess must give the same image as preProcessing() in the
    given TestSimulation.py, or the model drives on different input."""
    import cv2

    # Copied from the provided TestSimulation.py.
    def instructor_preprocessing(img):
        img = img[60:135, :, :]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.resize(img, (200, 66))
        img = img / 255
        return img

    frame = random_frame(2)
    np.testing.assert_allclose(preprocess(frame),
                               instructor_preprocessing(frame), atol=1e-6)


def test_flip_reverses_steering():
    frame = np.arange(160 * 320 * 3, dtype=np.uint8).reshape(160, 320, 3)
    flipped, angle = flip(frame, 0.25)
    assert angle == -0.25
    assert np.array_equal(flipped[:, 0], frame[:, -1])


def test_augment_only_changes_some_images():
    rng = np.random.default_rng(1)
    frame = np.full((160, 320, 3), 128, np.uint8)
    frame[:, :160] = 30  # asymmetric so a flip is detectable
    untouched = sum(
        np.array_equal(random_augment(frame, 0.1, rng)[0], frame)
        for _ in range(200)
    )
    # With p=0.5 for 5 transforms, ~1/32 of images are left untouched.
    assert 0 < untouched < 200


def test_batch_generator_shapes(dataset):
    df = load_datasets([str(dataset)])
    gen = batch_generator(df["center"].to_numpy(),
                          df["steering"].to_numpy(),
                          batch_size=8, training=True, seed=0)
    images, labels = next(gen)
    assert images.shape == (8, *config.INPUT_SHAPE)
    assert labels.shape == (8,)


def test_model_matches_figure_7():
    from selfdriving.model import build_nvidia_model

    model = build_nvidia_model()
    conv_shapes = [tuple(layer.output.shape[1:]) for layer in model.layers
                   if layer.name.startswith("conv2d")]
    assert conv_shapes == [(31, 98, 24), (14, 47, 36), (5, 22, 48),
                           (3, 20, 64), (1, 18, 64)]
    assert model.output_shape == (None, 1)
