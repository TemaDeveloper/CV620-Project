"""Nvidia end-to-end driving CNN (assignment section 7, Figure 7).

Layer sizes, with the 66 x 200 x 3 input:

    Conv 24 @ 5x5, stride 2  -> 31 x 98 x 24
    Conv 36 @ 5x5, stride 2  -> 14 x 47 x 36
    Conv 48 @ 5x5, stride 2  ->  5 x 22 x 48
    Conv 64 @ 3x3            ->  3 x 20 x 64
    Conv 64 @ 3x3            ->  1 x 18 x 64
    Flatten                  ->  1152
    Dense 100 -> Dense 50 -> Dense 10 -> Dense 1 (steering angle)

(Figure 7 labels the flatten layer "1164 neurons"; with this input size the
convolution output is 1 x 18 x 64 = 1152 values, which is what Keras builds.)

Input normalisation (pixel / 255) is done in ``preprocessing.preprocess``.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from . import config


def build_nvidia_model(
    learning_rate: float = config.LEARNING_RATE, dropout: float = 0.0
) -> keras.Model:
    """Build and compile the Nvidia model for steering-angle regression.

    ELU activations keep gradients flowing for negative inputs (steering can
    be negative). ``dropout`` > 0 adds dropout before the dense layers, which
    helps if validation loss starts rising while training loss keeps falling.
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
