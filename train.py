"""Train the Nvidia steering model on recorded simulator data.

Example:
    python train.py --data data/track1_forward data/track1_reverse

What it saves:
    model.h5                  the final model, used by TestSimulation.py
    outputs/best_model.h5     the epoch with the lowest validation loss
    outputs/*.png             histograms, preprocessing and augmentation
                              samples, and the training loss plot
    outputs/history.csv       the loss for each epoch
"""

import argparse
import os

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


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", nargs="+", default=["data"],
                        help="one or more folders, each with "
                             "driving_log.csv and IMG/")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--steps-per-epoch", type=int,
                        default=config.STEPS_PER_EPOCH)
    parser.add_argument("--validation-steps", type=int,
                        default=config.VALIDATION_STEPS)
    parser.add_argument("--samples-per-bin", type=int,
                        default=config.SAMPLES_PER_BIN,
                        help="max frames per steering bin when balancing "
                             "(Figure 5)")
    parser.add_argument("--learning-rate", type=float,
                        default=config.LEARNING_RATE)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=0,
                        help="stop early after this many epochs with no "
                             "better val_loss (0 = off)")
    parser.add_argument("--model-path", default="model.h5")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    # TensorFlow is imported here so --help shows up right away. The
    # setting hides its info messages and has to come before the import.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    from selfdriving.model import build_nvidia_model

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # 1. Load the data and look at it (section 4).
    df = load_datasets(args.data)
    print(f"Loaded {len(df)} frames from {len(args.data)} folder(s).")
    plot_steering_histogram(df,
                            os.path.join(out, "steering_before_balancing.png"),
                            "Before balancing", args.samples_per_bin)

    # 2. Balance the steering angles (Figure 5).
    df = balance_data(df, samples_per_bin=args.samples_per_bin,
                      seed=args.seed)
    print(f"After balancing: {len(df)} frames.")
    plot_steering_histogram(df,
                            os.path.join(out, "steering_after_balancing.png"),
                            "After balancing", args.samples_per_bin)

    # 3. Split into training and validation sets.
    train_df, valid_df = train_test_split(
        df, test_size=config.VALIDATION_SPLIT, random_state=args.seed)
    print(f"Training frames: {len(train_df)}  "
          f"Validation frames: {len(valid_df)}")
    plots.plot_split(train_df, valid_df,
                     os.path.join(out, "train_valid_split.png"))

    # 4. Sample pictures of preprocessing (section 5) and augmentation
    #    (section 4), using the frame with the sharpest turn.
    sharpest = np.argmax(np.abs(train_df["steering"].to_numpy()))
    turning = train_df.iloc[int(sharpest)]
    plots.plot_preprocessing(turning["center"],
                             os.path.join(out, "preprocessing_steps.png"))
    plots.plot_augmentations(turning["center"], float(turning["steering"]),
                             os.path.join(out, "augmentation_examples.png"))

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
        keras.callbacks.ModelCheckpoint(os.path.join(out, "best_model.h5"),
                                        monitor="val_loss",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(os.path.join(out, "history.csv")),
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

    # 7. Plot the loss and save the final model.
    plots.plot_history(history.history,
                       os.path.join(out, "training_history.png"))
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
