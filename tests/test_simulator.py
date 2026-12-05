"""Checks for the simulator server in TestSimulation.py (no simulator needed).

We send the server a fake camera frame, the same way the simulator does, and
check what it sends back. The real model is swapped for a fake one that
always gives the same steering angle, so the answer is known.

Run with:  python -m pytest -q
"""

import base64
from io import BytesIO

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import TestSimulation
from selfdriving import config


def camera_frame(speed):
    """A telemetry message like the simulator sends: a JPEG and the speed."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (160, 320, 3), dtype=np.uint8)
    jpeg = BytesIO()
    Image.fromarray(pixels).save(jpeg, format="JPEG")
    return {
        "speed": str(speed),
        "image": base64.b64encode(jpeg.getvalue()).decode(),
    }


@pytest.fixture
def sent(monkeypatch):
    """Catch every message the server sends instead of sending it."""
    messages = []

    def fake_emit(event, data=None, skip_sid=None):
        messages.append((event, data))

    monkeypatch.setattr(TestSimulation.sio, "emit", fake_emit)
    monkeypatch.setattr(TestSimulation, "max_speed", 10.0)
    return messages


def use_fake_model(monkeypatch, angle):
    """Use a model that always predicts angle. Returns what it was given."""
    inputs = []

    def fake_model(image, training=False):
        inputs.append(image)
        return tf.constant([[angle]])

    monkeypatch.setattr(TestSimulation, "model", fake_model)
    return inputs


def test_server_sends_steering_and_throttle(monkeypatch, sent):
    inputs = use_fake_model(monkeypatch, 0.25)
    TestSimulation.telemetry("sid", camera_frame(speed=4.0))

    assert len(sent) == 1
    event, data = sent[0]
    assert event == "steer"
    assert float(data["steering_angle"]) == pytest.approx(0.25)
    # The throttle goes down as the car gets close to max_speed: 1 - 4/10.
    assert float(data["throttle"]) == pytest.approx(0.6)
    # The model got one preprocessed image, the size it was trained on.
    assert inputs[0].shape == (1,) + config.INPUT_SHAPE


def test_server_keeps_steering_between_minus_1_and_1(monkeypatch, sent):
    use_fake_model(monkeypatch, 2.5)
    TestSimulation.telemetry("sid", camera_frame(speed=4.0))
    assert float(sent[0][1]["steering_angle"]) == 1.0

    use_fake_model(monkeypatch, -3.0)
    TestSimulation.telemetry("sid", camera_frame(speed=4.0))
    assert float(sent[1][1]["steering_angle"]) == -1.0


def test_server_hands_back_control_in_manual_mode(sent):
    # The simulator sends an empty message when it's in manual mode.
    TestSimulation.telemetry("sid", None)
    assert sent == [("manual", {})]


def test_server_stops_the_car_when_the_simulator_connects(sent):
    TestSimulation.connect("sid", {})
    assert sent == [("steer", {"steering_angle": "0.0", "throttle": "0.0"})]
