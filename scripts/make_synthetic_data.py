"""Make a small fake recording, to test the code without the simulator.

It draws a simple road (a grey shape with yellow edges) that curves with the
steering angle, and saves it the same way the simulator does: 160 x 320 JPEGs
in IMG/ and a driving_log.csv with no header and full Windows paths.

This is ONLY for checking that the code runs from start to end. The real
model has to be trained on data recorded in the simulator.

    python scripts/make_synthetic_data.py --out data/synthetic --frames 600
"""

import argparse
import csv
import os

import cv2
import numpy as np


def draw_frame(steering, rng):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    img_dir = os.path.join(args.out, "IMG")
    os.makedirs(img_dir, exist_ok=True)

    csv_path = os.path.join(args.out, "driving_log.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        for i in range(args.frames):
            # Like real driving: mostly straight, some turns.
            if rng.random() < 0.5:
                steering = 0.0
            else:
                steering = float(np.clip(rng.normal(0, 0.3), -1, 1))
            names = [f"{cam}_{i:05d}.jpg" for cam in ("center", "left",
                                                      "right")]
            cv2.imwrite(os.path.join(img_dir, names[0]),
                        draw_frame(steering, rng))
            win_paths = [f"C:\\Users\\student\\sim\\IMG\\{n}" for n in names]
            writer.writerow(win_paths + [f"{steering:.6f}", 0.5, 0, 9.0])
    print(f"Wrote {args.frames} frames to {args.out}")


if __name__ == "__main__":
    main()
