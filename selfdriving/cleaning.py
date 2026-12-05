"""Remove bad stretches from a recording before training (section 4).

A recording keeps everything that happened while the record button was on,
including moments where the driver went off the road or stopped. The model
copies whatever is in the data, so those frames teach it to drive onto the
dirt. This module finds them so they can be dropped:

* Off the road: the patch of ground just in front of the bonnet is
  sand-coloured (yellow-brown) instead of grey asphalt.
* Drifting: a short margin of frames before and after each off-road stretch,
  where the car is heading towards the dirt or coming back from it.
* Stopped: speed below 1 mph (turning the car around, waiting).

The thresholds were checked by eye on frames from our own recordings.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

# Patch of the 160 x 320 frame just in front of the bonnet (rows, columns).
PATCH_ROWS = slice(105, 130)
PATCH_COLS = slice(110, 210)
# Sand / dirt in OpenCV HSV: hue 10-30 (yellow-brown), clearly saturated.
# Asphalt is grey, so its saturation is low.
SAND_HUE = (10, 30)
SAND_MIN_SATURATION = 70
# A frame is off the road when more than half of the patch is sand.
OFFROAD_SHARE = 0.5
# Frames dropped on each side of an off-road stretch (~1.5 s at ~14 fps).
MARGIN_FRAMES = 20
MIN_SPEED = 1.0  # mph


def sand_share(image_bgr: np.ndarray) -> float:
    """Share (0..1) of the ground patch ahead of the car that is sand."""
    patch = image_bgr[PATCH_ROWS, PATCH_COLS]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[..., 0], hsv[..., 1]
    sand = ((hue >= SAND_HUE[0]) & (hue <= SAND_HUE[1])
            & (sat > SAND_MIN_SATURATION))
    return float(sand.mean())


def is_offroad(image_bgr: np.ndarray) -> bool:
    return sand_share(image_bgr) > OFFROAD_SHARE


def widen(mask: np.ndarray, margin: int) -> np.ndarray:
    """Also mark ``margin`` frames before and after every marked frame."""
    if margin <= 0 or not mask.any():
        return mask.copy()
    kernel = np.ones(2 * margin + 1, dtype=int)
    return np.convolve(mask.astype(int), kernel, mode="same") > 0


def keep_mask(
    offroad: np.ndarray,
    speed: np.ndarray,
    margin: int = MARGIN_FRAMES,
    min_speed: float = MIN_SPEED,
) -> np.ndarray:
    """True for frames worth training on: on the road, away from the dirt,
    and moving."""
    return ~widen(np.asarray(offroad, dtype=bool), margin) & (
        np.asarray(speed, dtype=float) >= min_speed)


def summarize(log: pd.DataFrame, offroad: np.ndarray,
              keep: np.ndarray) -> str:
    """One line describing what cleaning kept."""
    steering = log["steering"].astype(float)[keep]
    return (f"{len(log)} frames, off the road {offroad.mean():.0%}, "
            f"kept {keep.sum()} ({keep.mean():.0%}); kept steering: "
            f"left {(steering < 0).mean():.0%}, "
            f"right {(steering > 0).mean():.0%}, "
            f"straight {(steering == 0).mean():.0%}")
