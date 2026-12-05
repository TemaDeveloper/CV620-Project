"""Drive the car in the Udacity simulator with our model (section 8).

1. Run:  python TestSimulation.py            (uses model.h5)
         python TestSimulation.py --model outputs/best_model.h5 --speed 12
2. Open the simulator, pick the same track, and click Autonomous Mode.

The simulator connects on port 4567 and sends a "telemetry" message for each
frame, with the center camera image and the speed. We preprocess the image
the same way as in training, predict the steering angle, and send back a
"steer" message with the steering angle and the throttle.

The simulator only works with old Socket.IO versions, so requirements.txt
pins python-socketio 4.2.1 and python-engineio 3.8.2.post1.
"""

import argparse
import base64
import os
from io import BytesIO

import eventlet
import eventlet.wsgi
import numpy as np
import socketio
from PIL import Image

from selfdriving import config
from selfdriving.preprocessing import preprocess

sio = socketio.Server()
app = socketio.WSGIApp(sio)
model = None  # the Keras model, loaded in main()
max_speed = config.MAX_SPEED


def send_control(steering_angle, throttle):
    sio.emit(
        "steer",
        data={
            "steering_angle": str(steering_angle),
            "throttle": str(throttle),
        },
        skip_sid=True,
    )


@sio.on("connect")
def connect(sid, environ):
    print("Simulator connected")
    send_control(0.0, 0.0)


@sio.on("telemetry")
def telemetry(sid, data=None):
    if not data:
        # The simulator is in manual mode, so give control back to the user.
        sio.emit("manual", data={}, skip_sid=True)
        return

    speed = float(data["speed"])
    jpeg = BytesIO(base64.b64decode(data["image"]))
    frame = np.asarray(Image.open(jpeg).convert("RGB"))
    # The model takes a batch, so we wrap the one image in a list.
    image = np.array([preprocess(frame)])

    # Calling the model directly is faster than model.predict for one image.
    steering = float(model(image, training=False).numpy()[0, 0])
    steering = float(np.clip(steering, -1.0, 1.0))
    # Less throttle as the car gets close to max_speed (below 0 = brake).
    throttle = 1.0 - speed / max_speed

    print(f"steering {steering:+.4f}   throttle {throttle:+.3f}   "
          f"speed {speed:5.2f}")
    send_control(steering, throttle)


def main():
    global model, max_speed
    parser = argparse.ArgumentParser(
        description="Serve steering predictions to the simulator.")
    parser.add_argument("--model", default="model.h5",
                        help="path to the trained model")
    parser.add_argument("--speed", type=float, default=config.MAX_SPEED,
                        help="target top speed (mph)")
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    args = parser.parse_args()

    # TensorFlow is imported here so --help shows up right away. The
    # setting hides its info messages and has to come before the import.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow import keras

    max_speed = args.speed
    model = keras.models.load_model(args.model, compile=False)
    # One practice call, so the first simulator frame isn't slow.
    blank = np.zeros((1, config.IMAGE_HEIGHT, config.IMAGE_WIDTH,
                      config.IMAGE_CHANNELS), dtype=np.float32)
    model(blank, training=False)
    print(f"Loaded {args.model}. "
          f"Waiting for the simulator on port {args.port} ...")

    eventlet.wsgi.server(eventlet.listen(("", args.port)), app)


if __name__ == "__main__":
    main()
