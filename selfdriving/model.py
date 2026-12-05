"""The Nvidia model (project PDF section 7, Figure 7).

Layer sizes with a 66 x 200 x 3 input:

    Conv 24 @ 5x5, stride 2  -> 31 x 98 x 24
    Conv 36 @ 5x5, stride 2  -> 14 x 47 x 36
    Conv 48 @ 5x5, stride 2  ->  5 x 22 x 48
    Conv 64 @ 3x3            ->  3 x 20 x 64
    Conv 64 @ 3x3            ->  1 x 18 x 64
    Flatten                  ->  1152
    Dense 100 -> Dense 50 -> Dense 10 -> Dense 1 (steering angle)

Figure 7 says "1164 neurons" after Flatten, but 1 x 18 x 64 is 1152, and
that's what Keras builds. The 1164 comes from the original Nvidia paper.

Dividing the pixels by 255 happens in preprocessing.preprocess.
"""

from tensorflow import keras
from tensorflow.keras import layers

from . import config


def build_nvidia_model(learning_rate=config.LEARNING_RATE, dropout=0.0):
    """Build and compile the model. It predicts one steering angle.

    ELU gives a small negative output instead of 0 for negative inputs, so
    neurons keep learning. The last Dense(1) has no activation, which is what
    lets it predict negative angles (left turns). If dropout
    is more than 0, a dropout layer goes before the dense layers. That helps
    when the validation loss goes up while the training loss keeps going down.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=config.INPUT_SHAPE),
            layers.Conv2D(24, (5, 5), strides=(2, 2), activation="elu"),
            layers.Conv2D(36, (5, 5), strides=(2, 2), activation="elu"),
            layers.Conv2D(48, (5, 5), strides=(2, 2), activation="elu"),
            layers.Conv2D(64, (3, 3), activation="elu"),
            layers.Conv2D(64, (3, 3), activation="elu"),
            layers.Flatten(),
            layers.Dropout(dropout),
            layers.Dense(100, activation="elu"),
            layers.Dense(50, activation="elu"),
            layers.Dense(10, activation="elu"),
            layers.Dense(1),
        ],
        name="nvidia_steering",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model
