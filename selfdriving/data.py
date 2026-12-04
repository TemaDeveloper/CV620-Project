"""Loading, checking and balancing the recorded simulator data.

This covers project PDF sections 3 (the recorded data) and 4 (looking at the
data and balancing it).
"""

import os

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import config


def _image_name(recorded_path):
    """Get just the file name from a recorded image path.

    The simulator saves full paths from the computer that recorded the data,
    often Windows paths with backslashes. Keeping only the file name lets the
    same CSV work on any of our computers.
    """
    return recorded_path.strip().replace("\\", "/").split("/")[-1]


def load_driving_log(data_dir):
    """Read one recording folder (driving_log.csv and IMG/).

    Returns a DataFrame with two columns: center (the full path to the
    center camera image) and steering. The project only uses the center
    camera and the steering angle.
    """
    csv_path = os.path.join(data_dir, "driving_log.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No driving_log.csv in {data_dir}")

    df = pd.read_csv(csv_path, names=config.CSV_COLUMNS, header=None)
    # Some recordings have a header row. Drop it if it's there.
    df = df[df["center"].str.strip().str.lower() != "center"]

    img_dir = os.path.join(data_dir, "IMG")
    df["center"] = [os.path.join(img_dir, _image_name(p))
                    for p in df["center"]]
    df["steering"] = df["steering"].astype(float)
    return df[["center", "steering"]].reset_index(drop=True)


def load_datasets(data_dirs):
    """Load a list of recording folders and put them together.

    This lets each of us record laps into a different folder. Rows whose
    image file is missing get dropped, with a warning.
    """
    frames = [load_driving_log(d) for d in data_dirs]
    df = pd.concat(frames, ignore_index=True)

    exists = df["center"].apply(os.path.exists)
    missing = len(df) - exists.sum()
    if missing > 0:
        print(f"Warning: {missing} rows point to missing images "
              "and were dropped.")
    df = df[exists].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No usable rows found. Check the data folder paths.")
    return df


def steering_histogram(steering, bins=config.HIST_BINS):
    """Count the steering angles in each bin, from -1 to 1."""
    hist, edges = np.histogram(steering, bins=bins, range=(-1.0, 1.0))
    centers = (edges[:-1] + edges[1:]) * 0.5
    return hist, edges, centers


def balance_data(df, samples_per_bin=config.SAMPLES_PER_BIN,
                 bins=config.HIST_BINS, seed=config.RANDOM_SEED):
    """Keep at most samples_per_bin rows in each steering bin.

    Most frames are driving straight (steering 0). If we keep them all, the
    model learns to always say about 0 and goes off the road in turns. So we
    randomly drop the extra rows from bins that are too full. That gives the
    shape in Figure 5: the peak at 0 gets cut, and the turns stay.
    """
    rng = np.random.default_rng(seed)
    _, edges, _ = steering_histogram(df["steering"].to_numpy(), bins)
    # np.digitize gives the bin number of each row. np.clip keeps -1 and 1
    # inside the first and last bins.
    bin_ids = np.clip(np.digitize(df["steering"], edges) - 1, 0, bins - 1)

    keep = []
    for b in range(bins):
        rows = np.where(bin_ids == b)[0]
        if len(rows) > samples_per_bin:
            rows = rng.choice(rows, samples_per_bin, replace=False)
        keep.extend(rows.tolist())

    return df.iloc[sorted(keep)].reset_index(drop=True)


def plot_steering_histogram(df, out_path, title,
                            samples_per_bin=config.SAMPLES_PER_BIN,
                            bins=config.HIST_BINS):
    """Save a steering histogram, with a line at the max per bin."""
    hist, edges, centers = steering_histogram(df["steering"].to_numpy(), bins)
    width = edges[1] - edges[0]

    # A plain Figure (no pyplot) saves straight to a file, so it doesn't need
    # a screen.
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.bar(centers, hist, width=width * 0.9)
    ax.plot((-1, 1), (samples_per_bin, samples_per_bin),
            label="samples per bin cap")
    ax.set_xlabel("Steering angle")
    ax.set_ylabel("Number of frames")
    ax.set_title(f"{title} ({len(df)} frames)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
