"""Checks for removing off-road and stopped frames (selfdriving/cleaning.py).

Run with:  python -m pytest -q
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from selfdriving import cleaning, config

# The repo root is on sys.path thanks to the root-level conftest.py.
ROOT = Path(__file__).resolve().parents[1]

ASPHALT_BGR = (110, 110, 110)  # grey
SAND_BGR = (90, 170, 210)      # yellow-brown, like the dirt on track 1


def frame(ground_bgr):
    """A 160 x 320 frame: sky on top, the given ground colour below."""
    image = np.zeros((160, 320, 3), np.uint8)
    image[:70] = (235, 206, 135)
    image[70:] = ground_bgr
    return image


def test_asphalt_is_on_road_and_sand_is_off_road():
    assert cleaning.sand_share(frame(ASPHALT_BGR)) == 0.0
    assert not cleaning.is_offroad(frame(ASPHALT_BGR))
    assert cleaning.is_offroad(frame(SAND_BGR))


def test_margin_drops_frames_around_off_road_stretch():
    offroad = np.zeros(100, dtype=bool)
    offroad[50:55] = True
    keep = cleaning.keep_mask(offroad, np.full(100, 15.0), margin=10)
    assert keep[:40].all() and keep[65:].all()
    assert not keep[40:65].any()


def test_margin_works_on_short_recordings():
    # A recording shorter than the margin window used to crash.
    offroad = np.zeros(10, dtype=bool)
    offroad[5] = True
    keep = cleaning.keep_mask(offroad, np.full(10, 15.0), margin=20)
    assert not keep.any()


def test_stopped_frames_are_dropped():
    speed = np.array([0.0, 0.5, 5.0, 20.0])
    keep = cleaning.keep_mask(np.zeros(4, dtype=bool), speed, margin=0)
    assert keep.tolist() == [False, False, True, True]


def test_script_writes_cleaned_copy(tmp_path):
    src = tmp_path / "rec"
    (src / "IMG").mkdir(parents=True)
    rows = []
    for i in range(60):
        ground = SAND_BGR if 28 <= i < 32 else ASPHALT_BGR
        name = f"center_{i:03d}.jpg"
        cv2.imwrite(str(src / "IMG" / name), frame(ground))
        speed = 0.0 if i < 3 else 15.0
        rows.append([f"C:\\sim\\IMG\\{name}", "l.jpg", "r.jpg",
                     0.1, 0.5, 0, speed])
    pd.DataFrame(rows).to_csv(src / "driving_log.csv", header=False,
                              index=False)

    out = tmp_path / "clean"
    subprocess.run([sys.executable, str(ROOT / "scripts" /
                                        "clean_recording.py"),
                    str(src), "--out", str(out), "--margin", "5"],
                   check=True)

    cleaned = pd.read_csv(out / "rec" / "driving_log.csv", header=None,
                          names=config.CSV_COLUMNS)
    # 60 frames - 3 stopped - (4 off-road + 5 on each side = 14) = 43
    assert len(cleaned) == 43
    assert len(list((out / "rec" / "IMG").iterdir())) == 43
    assert (src / "driving_log.csv").exists()  # original untouched
    assert (out / "rec" / "cleaning.txt").exists()
