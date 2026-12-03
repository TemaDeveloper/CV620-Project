"""Train the Nvidia steering model on recorded simulator data.

Example:
    python train.py --data data/track1_forward data/track1_reverse

Outputs:
    model.h5                  final model used by TestSimulation.py
    outputs/best_model.h5     checkpoint with the lowest validation loss
    outputs/*.png             histograms, preprocessing/augmentation samples
                              and the training-history plot
    outputs/history.csv       loss values per epoch
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from selfdriving import config, plots
from selfdriving.batching import batch_generator
from selfdriving.data import (
    balance_data,
    load_datasets,
    plot_steering_histogram,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", nargs="+", default=["data"],
                   help="one or more folders, each containing "
                        "driving_log.csv and IMG/")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--steps-per-epoch", type=int,
                   default=config.STEPS_PER_EPOCH)
    p.add_argument("--validation-steps", type=int,
                   default=config.VALIDATION_STEPS)
    p.add_argument("--samples-per-bin", type=int,
                   default=config.SAMPLES_PER_BIN,
                   help="cap per steering bin when balancing (Figure 5)")
    p.add_argument("--learning-rate", type=float,
                   default=config.LEARNING_RATE)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=0,
                   help="stop early after this many epochs without a "
                        "val_loss improvement (0 = off)")
    p.add_argument("--model-path", default="model.h5")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Import TensorFlow only after argument parsing so `--help` is instant,
    # and hide its info logs (the variable must be set before the import).
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    from selfdriving.model import build_nvidia_model

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # 1. Load and review the data (section 4).
    df = load_datasets(args.data)
    print(f"Loaded {len(df)} frames from {len(args.data)} folder(s).")
    plot_steering_histogram(df, out / "steering_before_balancing.png",
                            "Before balancing", args.samples_per_bin)

    # 2. Balance the steering distribution (Figure 5).
    df = balance_data(df, samples_per_bin=args.samples_per_bin,
                      seed=args.seed)
    print(f"After balancing: {len(df)} frames.")
    plot_steering_histogram(df, out / "steering_after_balancing.png",
                            "After balancing", args.samples_per_bin)

    # 3. Split into training and validation sets.
    train_df, valid_df = train_test_split(
        df, test_size=config.VALIDATION_SPLIT, random_state=args.seed)
    print(f"Training frames: {len(train_df)}  "
          f"Validation frames: {len(valid_df)}")
    plots.plot_split(train_df, valid_df, out / "train_valid_split.png")

    # 4. Sample figures for preprocessing (section 5) and augmentation
    #    (section 4), using the frame with the sharpest turn.
    sharpest = np.argmax(np.abs(train_df["steering"].to_numpy()))
    turning = train_df.iloc[int(sharpest)]
    plots.plot_preprocessing(turning["center"],
                             out / "preprocessing_steps.png")
    plots.plot_augmentations(turning["center"], float(turning["steering"]),
                             out / "augmentation_examples.png")

    # 5. Build the Nvidia model (section 7, Figure 7).
    model = build_nvidia_model(learning_rate=args.learning_rate,
                               dropout=args.dropout)
    model.summary()

    # 6. Train with the batch generators (section 6).
    train_gen = batch_generator(
        train_df["center"].to_numpy(), train_df["steering"].to_numpy(),
        args.batch_size, training=True, seed=args.seed)
    valid_gen = batch_generator(
        valid_df["center"].to_numpy(), valid_df["steering"].to_numpy(),
        args.batch_size, training=False, seed=args.seed + 1)

    callbacks = [
        keras.callbacks.ModelCheckpoint(str(out / "best_model.h5"),
                                        monitor="val_loss",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    if args.patience > 0:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience,
            restore_best_weights=True))

    history = model.fit(
        train_gen,
        steps_per_epoch=args.steps_per_epoch,
        epochs=args.epochs,
        validation_data=valid_gen,
        validation_steps=args.validation_steps,
        callbacks=callbacks,
        verbose=2,  # one line per epoch
    )

    # 7. Plot the training graphs and save the final model.
    plots.plot_history(history.history, out / "training_history.png")
    model.save(args.model_path)

    hist = pd.DataFrame(history.history)
    best = int(hist["val_loss"].idxmin())
    print(f"\nSaved model to {args.model_path}")
    print(f"Best epoch: {best + 1}  "
          f"val_loss={hist['val_loss'][best]:.4f}  "
          f"(final train loss {hist['loss'].iloc[-1]:.4f}, "
          f"val_loss {hist['val_loss'].iloc[-1]:.4f})")
    print(f"Figures and history saved in {out}/")


if __name__ == "__main__":
    main()
