"""Loading, inspecting and balancing the recorded simulator data.

Covers assignment sections 3 (data collection output) and 4 (reviewing and
balancing the dataset).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import config


def _image_name(recorded_path: str) -> str:
    """Return only the file name of a recorded image path.

    The simulator writes absolute paths from the machine that recorded the
    data (often Windows paths with backslashes). Keeping just the file name
    lets the same CSV work on any team member's computer.
    """
    return recorded_path.strip().replace("\\", "/").split("/")[-1]


def load_driving_log(data_dir: str | os.PathLike) -> pd.DataFrame:
    """Read one recording folder (``driving_log.csv`` + ``IMG/``).

    Returns a DataFrame with ``center`` (full path to the centre-camera image)
    and ``steering``. Only the centre camera and the steering angle are used,
    as the assignment requires.
    """
    data_dir = Path(data_dir)
    csv_path = data_dir / "driving_log.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No driving_log.csv in {data_dir}")

    df = pd.read_csv(csv_path, names=config.CSV_COLUMNS, header=None)
    # Some recordings contain a header row; drop it if present.
    df = df[df["center"].str.strip().str.lower() != "center"]

    img_dir = data_dir / "IMG"
    df["center"] = [str(img_dir / _image_name(p)) for p in df["center"]]
    df["steering"] = df["steering"].astype(float)
    return df[["center", "steering"]].reset_index(drop=True)


def load_datasets(data_dirs: list[str]) -> pd.DataFrame:
    """Load and concatenate several recording folders.

    Useful when each team member records their own laps into a separate folder.
    Rows whose image file is missing are dropped with a warning.
    """
    frames = [load_driving_log(d) for d in data_dirs]
    df = pd.concat(frames, ignore_index=True)

    exists = df["center"].map(os.path.exists)
    missing = int((~exists).sum())
    if missing:
        print(f"Warning: {missing} rows point to missing images "
              "and were dropped.")
    df = df[exists].reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable rows found. Check the data folder paths.")
    return df


def steering_histogram(steering: np.ndarray, bins: int = config.HIST_BINS):
    """Histogram of steering angles over the fixed range [-1, 1]."""
    hist, edges = np.histogram(steering, bins=bins, range=(-1.0, 1.0))
    centers = (edges[:-1] + edges[1:]) * 0.5
    return hist, edges, centers


def balance_data(
    df: pd.DataFrame,
    samples_per_bin: int = config.SAMPLES_PER_BIN,
    bins: int = config.HIST_BINS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Cap every steering-angle bin at ``samples_per_bin`` rows.

    Most recorded frames are straight driving (steering == 0). Left as is, the
    network learns to always predict ~0 and drifts off the road in curves.
    Randomly dropping the excess rows from over-full bins gives the shape in
    Figure 5: a peak at 0 that is capped, with the turning angles kept.
    """
    rng = np.random.default_rng(seed)
    _, edges, _ = steering_histogram(df["steering"].to_numpy(), bins)
    # np.digitize gives the bin index of each row; clip so +-1.0 stay in range.
    bin_ids = np.clip(np.digitize(df["steering"], edges) - 1, 0, bins - 1)

    keep = []
    for b in range(bins):
        idx = np.flatnonzero(bin_ids == b)
        if len(idx) > samples_per_bin:
            idx = rng.choice(idx, samples_per_bin, replace=False)
        keep.extend(idx.tolist())

    return df.iloc[sorted(keep)].reset_index(drop=True)


def plot_steering_histogram(
    df: pd.DataFrame,
    out_path: str | os.PathLike,
    title: str,
    samples_per_bin: int = config.SAMPLES_PER_BIN,
    bins: int = config.HIST_BINS,
) -> None:
    """Save a steering-angle histogram with the per-bin cap drawn as a line."""
    hist, edges, centers = steering_histogram(df["steering"].to_numpy(), bins)
    width = edges[1] - edges[0]

    # A bare Figure (no pyplot) renders straight to a file, so no display or
    # GUI backend is needed.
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
