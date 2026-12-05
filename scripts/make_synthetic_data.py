"""Generate a small fake recording to test the pipeline without the simulator.

Draws a simple road (grey trapezoid with yellow edges) whose curve matches the
steering label, saved in the simulator's exact format (160 x 320 JPEGs in IMG/
and a header-less driving_log.csv with Windows-style absolute paths).

This is ONLY for checking that the code runs end to end. The real model must
be trained on data recorded in the simulator.

    python scripts/make_synthetic_data.py --out data/synthetic --frames 600
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def draw_frame(steering: float, rng: np.random.Generator) -> np.ndarray:
    h, w = 160, 320
    img = np.zeros((h, w, 3), np.uint8)
    img[:70] = (235, 206, 135)  # sky (BGR)
    img[70:] = (60, 140, 90)  # grass
    shift = int(steering * 120)
    top_l, top_r = 140 + shift, 180 + shift
    road = np.array([[40, h], [w - 40, h], [top_r, 70], [top_l, 70]], np.int32)
    cv2.fillPoly(img, [road], (110, 110, 110))
    cv2.line(img, (40, h), (top_l, 70), (0, 215, 255), 3)
    cv2.line(img, (w - 40, h), (top_r, 70), (0, 215, 255), 3)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "IMG").mkdir(parents=True, exist_ok=True)

    with open(out / "driving_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        for i in range(args.frames):
            # Like real driving: mostly straight, some turns.
            if rng.random() < 0.5:
                steering = 0.0
            else:
                steering = float(np.clip(rng.normal(0, 0.3), -1, 1))
            cams = ("center", "left", "right")
            names = [f"{cam}_{i:05d}.jpg" for cam in cams]
            cv2.imwrite(str(out / "IMG" / names[0]), draw_frame(steering, rng))
            win_paths = [f"C:\\Users\\student\\sim\\IMG\\{n}" for n in names]
            writer.writerow([*win_paths, f"{steering:.6f}", 0.5, 0, 9.0])
    print(f"Wrote {args.frames} frames to {out}")


if __name__ == "__main__":
    main()
