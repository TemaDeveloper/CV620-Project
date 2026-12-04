"""Figures we save during training, for the README and the slides.

Each function makes a plain matplotlib Figure (no pyplot) and saves it to a
PNG file, so it doesn't need a screen.
"""

import numpy as np
from matplotlib.figure import Figure

from . import augmentation, config
from .preprocessing import crop_road, load_image, preprocess


def plot_split(train, valid, out_path):
    """Steering angles in the training set and the validation set."""
    fig = Figure(figsize=(10, 4))
    axes = fig.subplots(1, 2, sharey=True)
    sets = [(axes[0], train, "Training"), (axes[1], valid, "Validation")]
    for ax, df, name in sets:
        ax.hist(df["steering"], bins=config.HIST_BINS, range=(-1, 1),
                width=0.05)
        ax.set_title(f"{name} set ({len(df)} frames)")
        ax.set_xlabel("Steering angle")
    axes[0].set_ylabel("Number of frames")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


def plot_preprocessing(image_path, out_path):
    """Show each preprocessing step on one frame.

    Shows the original with the crop lines, the cropped road, and the final
    image the model gets.
    """
    original = load_image(image_path)
    cropped = crop_road(original)
    final = preprocess(original)

    fig = Figure(figsize=(13, 3))
    axes = fig.subplots(1, 3)
    axes[0].imshow(original)
    axes[0].axhline(config.CROP_TOP, color="cyan")
    axes[0].axhline(config.CROP_BOTTOM, color="cyan")
    axes[0].set_title("Original (crop lines)")
    axes[1].imshow(cropped)
    axes[1].set_title(
        f"Cropped rows {config.CROP_TOP}-{config.CROP_BOTTOM}")
    # The YUV image is shown as if it were RGB, so the colours look off.
    axes[2].imshow(final)
    axes[2].set_title("YUV + blur + 200x66 (model input)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


def plot_augmentations(image_path, steering, out_path, seed=0):
    """Show each augmentation on its own, on the same frame."""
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

    fig = Figure(figsize=(12, 5))
    axes = fig.subplots(2, 3)
    for ax, (name, img, angle) in zip(axes.flatten(), samples):
        ax.imshow(img)
        ax.set_title(f"{name}  (steering {angle:+.3f})")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


def plot_history(history, out_path):
    """Training loss and validation loss for each epoch."""
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(epochs, history["loss"], marker="o", label="Training loss")
    ax.plot(epochs, history["val_loss"], marker="o",
            label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.set_title("Training history")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
