# CVI620 Final Project: Self-Driving Car

We trained a CNN to drive a car in the Udacity simulator. It looks at the front camera image and predicts the steering angle. To train it, we drove the car ourselves and recorded what the camera saw and how we steered, so the model learns to copy us.

Team: Artemii Fridriksen, Leo Atienza, Cynthia Salazar Benavides

## What's in the repo

- `train.py` loads the data, balances it, trains the model and saves `model.h5` plus the plots
- `TestSimulation.py` connects the model to the simulator
- `selfdriving/` has the actual pipeline, one file per step (data, augmentation, preprocessing, batching, model, plots). All the settings are in `config.py`
- `tests/` has a quick test for each step
- `scripts/make_synthetic_data.py` makes fake data so you can test the code without the simulator
- `scripts/clean_recording.py` removes the frames where the car was off the road or stopped (the detection is in `selfdriving/cleaning.py`)
- `course/` has the files we were given for the project, unchanged
- `docs/memory/` and `AGENTS.md` are our team notes
- `data/` is where recordings go (not committed, too big)
- `outputs/` is where the plots, `history.csv` and `best_model.h5` end up

## Setup

Use the main setup (`requirements.txt`, Python 3.8, TensorFlow 2.3) for training and for the simulator. A model saved with a newer TensorFlow won't load in 2.3.

On Windows:

```powershell
uv venv --python 3.8 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

If you don't have Python 3.8, install it with `uv python install 3.8` or from python.org. Without uv, run `py -3.8 -m venv .venv`, activate it, then run `pip install -r requirements.txt`. On Linux or an Intel Mac, activate with `source .venv/bin/activate`.

On an Apple Silicon Mac, TensorFlow 2.3 doesn't install, so that setup is only for writing code and running tests:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
```

To check that everything works, run `python -m pytest -q`. It takes about 15 seconds and doesn't need the simulator.

Don't upgrade `python-socketio` or `python-engineio`. With newer versions, the simulator connects but the car doesn't move.

## Recording data

Get the Term 1 simulator from https://github.com/udacity/self-driving-car-sim and unzip it. On Windows you run `beta_simulator.exe`. On a Mac, if it says the app is damaged, run `xattr -cr <path-to-the-app>` once.

Set it to 640 x 480, Fastest, Windowed and click Play. Pick the left track and Training Mode. Click Record, choose an empty folder like `data/track1_forward`, and click Record again to start. Drive about 5 laps in the middle of the road. Steering with the mouse gives smoother angles than the keys. Then record about 5 laps the other way into a new folder like `data/track1_reverse`.

Each folder gets a `driving_log.csv` and an `IMG/` folder. We only use the center camera and the steering angle. Recordings from different computers work together. Put each one in its own folder under `data/`. If you record into a folder that already has a recording, the simulator adds to it instead of starting over.

### Cleaning a recording

The model copies everything in the data, including the moments you drove onto the dirt. Before training, make a cleaned copy:

```bash
python scripts/clean_recording.py data/track1_forward data/track1_reverse --out data/clean
```

It drops frames where the ground just in front of the car is sand-coloured instead of grey asphalt, 20 frames (about 1.5 seconds) before and after each of those stretches, and frames where the car is going under 1 mph. The original folders aren't changed. Each cleaned folder has a `cleaning.txt` that says what was removed. Then train on the folders in `data/clean/`.

## Training

```bash
python train.py --data data/track1_forward data/track1_reverse
```

The defaults are 10 epochs, 300 steps per epoch, batches of 100, at most 1000 frames per steering bin, and a learning rate of 0.0001. You can change them with `--epochs`, `--steps-per-epoch`, `--batch-size`, `--samples-per-bin` and `--learning-rate`. If the model overfits, try `--dropout 0.3`. `--patience` stops training early when validation loss stops getting better (it's off by default).

When it's done you get `model.h5`, which is what `TestSimulation.py` uses, and `outputs/best_model.h5`, the epoch with the lowest validation loss. The histograms, sample images and loss plot go in `outputs/` too.

## Testing in the simulator

Activate the main setup and start the model:

```bash
python TestSimulation.py
```

Or with a different model and speed:

```bash
python TestSimulation.py --model outputs/best_model.h5 --speed 12
```

Wait until it says `Waiting for the simulator on port 4567 ...`, then open the simulator with the same settings, pick the same track and go into Autonomous Mode. The default top speed is 10 mph. If the car wobbles in sharp turns, slow it down.

## How it works

Most of a lap is straight driving, so most frames have a steering angle of 0. If you train on that, the model learns to always go straight. So we split the angles into 31 bins and keep at most 1000 frames in each one.

For augmentation, each training image has a 50% chance of each of these: a pan (up to 10%), a zoom (up to 1.3x), a small rotation (up to 5 degrees), a brightness change (x0.4 to x1.2) and a horizontal flip. When we flip an image we flip the steering angle too. We don't touch the validation images.

For preprocessing, we crop rows 60 to 135 so only the road is left, convert to YUV, apply a 3x3 Gaussian blur, resize to 200x66, then divide by 255. Training and the simulator use the same function so the model always sees the same kind of image.

The batch generator loads one batch at a time, so the whole dataset doesn't have to fit in memory.

The model is the Nvidia CNN from Figure 7. It has 5 conv layers (24, 36 and 48 filters of 5x5 with stride 2, then two layers of 64 filters of 3x3), then dense layers of 100, 50 and 10, and 1 output for the steering angle. We used ELU, Adam with a learning rate of 0.0001 and MSE loss. It's about 252,000 parameters. Figure 7 says 1164 after Flatten, but our last conv layer gives 1x18x64 = 1152 values, so that's what we use.

When driving, `TestSimulation.py` gets each frame on port 4567, predicts the steering angle and sends back a throttle of `1 - speed / max_speed`. So the car speeds up when it's slow and eases off near the top speed.

## Problems we ran into

The CSV saves full image paths from whatever computer recorded it, so it breaks on any other computer. Now we only keep the file name and look for it in the `IMG/` folder next to the CSV.

Most frames have a steering angle of 0, so the model leaned toward driving straight. Balancing the data fixed that.

Track 1 is mostly left turns, so we drove it both ways and added random flips.

Newer Socket.IO versions connect but the car doesn't move. We pinned `python-socketio==4.2.1` and `python-engineio==3.8.2.post1`, the same versions as the given `package_list.txt`.

A model saved in TensorFlow 2.22 won't load in 2.3, and the given `TestSimulation.py` crashes on NumPy 2. So the final model gets trained in the main setup.

We wanted our preprocessing to match the given `TestSimulation.py` exactly, so we use the same steps and the same resize, and there's a test that checks it.

`imgaug` doesn't work with NumPy 2, so we wrote the augmentations ourselves with OpenCV and NumPy.
