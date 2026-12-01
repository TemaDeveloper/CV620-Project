"""Figures saved during training, used for the report and presentation."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import augmentation, config
from .preprocessing import crop_road, load_image, preprocess


def plot_split(train: pd.DataFrame, valid: pd.DataFrame, out_path: str | os.PathLike) -> None:
    """Steering distribution of the training and validation splits side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, df, name in ((axes[0], train, "Training"), (axes[1], valid, "Validation")):
        ax.hist(df["steering"], bins=config.HIST_BINS, range=(-1, 1), width=0.05)
        ax.set_title(f"{name} set ({len(df)} frames)")
        ax.set_xlabel("Steering angle")
    axes[0].set_ylabel("Number of frames")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_preprocessing(image_path: str, out_path: str | os.PathLike) -> None:
    """Show each preprocessing step on one frame (original, crop, final input)."""
    original = load_image(image_path)
    cropped = crop_road(original)
    final = preprocess(original)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    axes[0].imshow(original)
    axes[0].axhline(config.CROP_TOP, color="cyan")
    axes[0].axhline(config.CROP_BOTTOM, color="cyan")
    axes[0].set_title("Original (crop lines)")
    axes[1].imshow(cropped)
    axes[1].set_title(f"Cropped rows {config.CROP_TOP}-{config.CROP_BOTTOM}")
    axes[2].imshow(final)  # YUV shown as if RGB, which is why colours look odd
    axes[2].set_title("YUV + blur + 200x66 (model input)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_augmentations(image_path: str, steering: float, out_path: str | os.PathLike, seed: int = 0) -> None:
    """Show every augmentation applied on its own to the same frame."""
    rng = np.random.default_rng(seed)
    image = load_image(image_path)
    flipped, flipped_steering = augmentation.flip(image, steering)
    samples = [
        ("Original", image, steering),
        ("Pan", augmentation.pan(image, rng), steering),
        ("Zoom", augmentation.zoom(image, rng), steering),
        ("Rotate", augmentation.rotate(image, rng), steering),
        ("Brightness", augmentation.adjust_brightness(image, rng), steering),
        ("Flip", flipped, flipped_steering),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 5))
    for ax, (name, img, angle) in zip(axes.ravel(), samples):
        ax.imshow(img)
        ax.set_title(f"{name}  (steering {angle:+.3f})")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_history(history: dict, out_path: str | os.PathLike) -> None:
    """Training vs validation loss per epoch."""
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["loss"], marker="o", label="Training loss")
    ax.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.set_title("Training history")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
