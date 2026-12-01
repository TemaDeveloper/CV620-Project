# Self-Driving Car with a CNN (CVI620 Final Project)

We trained a CNN to steer a car in the Udacity simulator. It looks at the front camera image and predicts the steering angle. We drove the car ourselves, recorded what the camera saw and how we steered, and the network learned to copy us.

**Team:** Artemii Fridriksen, Leo Atienza, Cynthia Salazar Benavides

## Project structure

```
train.py                 loads data, balances, trains, plots, saves model.h5
TestSimulation.py        runs the model in the simulator
requirements.txt         course setup (Python 3.8, TensorFlow 2.3)
requirements-macos.txt   Apple Silicon setup, for coding and tests only
selfdriving/
  config.py              all settings in one place
  data.py                reads driving_log.csv, steering histogram, balancing
  augmentation.py        pan, zoom, rotate, brightness, flip
  preprocessing.py       crop, YUV, blur, resize to 200x66, normalize
  batching.py            batch generator
  model.py               Nvidia CNN (Figure 7)
  plots.py               figures
scripts/
  make_synthetic_data.py fake data to test the code without the simulator
tests/
  test_pipeline.py       a check for each step
course/                  the instructor's files, unchanged
AGENTS.md, docs/memory/  team notes
data/                    recorded data (not committed)
outputs/                 figures, history.csv, best_model.h5
```

## Setup

Train and drive with the course setup. A model saved with the Mac setup (TensorFlow 2.22) won't load in TensorFlow 2.3.

**Windows (PowerShell)**
```powershell
uv venv --python 3.8 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
No Python 3.8? Get it with `uv python install 3.8` ([uv](https://docs.astral.sh/uv/)) or from python.org. No uv? Run `py -3.8 -m venv .venv`, activate it, then `pip install -r requirements.txt`. On Linux or an Intel Mac, activate with `source .venv/bin/activate`.

**Apple Silicon Mac** (coding and tests only, since TensorFlow 2.3 has no build for it)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
```

Check that it works (about 15 seconds, no simulator needed):
```bash
python -m pytest -q
```

Don't upgrade `python-socketio` or `python-engineio`. With newer versions the simulator connects, but the car never moves.

## Collect data

1. Download the Term 1 simulator from [udacity/self-driving-car-sim](https://github.com/udacity/self-driving-car-sim) and unzip it. On Windows, run `beta_simulator.exe`. On macOS, if it says the app is damaged, run `xattr -cr <path-to-the-app>` once.
2. Pick **640 x 480**, **Fastest**, **Windowed**, then **Play**.
3. Pick the **left track** and **Training Mode**.
4. Click **Record**, pick an empty folder like `data/track1_forward`, then click **Record** again to start.
5. Drive about 5 laps forward in the middle of the road. Steer with the mouse.
6. Record about 5 laps the other way into a new folder like `data/track1_reverse`.

Each folder gets a `driving_log.csv` and an `IMG/` folder. We only use the center image and the steering angle. You can mix recordings from different computers. Put each one in its own folder under `data/`.

## Train

```bash
python train.py --data data/track1_forward data/track1_reverse
```

| Option | Default | What it does |
|---|---|---|
| `--epochs` | 10 | passes over the data |
| `--steps-per-epoch` | 300 | batches per epoch |
| `--batch-size` | 100 | images per batch |
| `--samples-per-bin` | 1000 | max frames per steering bin |
| `--learning-rate` | 0.0001 | Adam learning rate |
| `--dropout` | 0.0 | dropout before the dense layers (try 0.3 if it overfits) |
| `--patience` | 0 (off) | stop early when validation loss stops improving |

Training saves `model.h5` (used by `TestSimulation.py`), `outputs/best_model.h5` (lowest validation loss), and the histograms, sample images and loss plot in `outputs/`.

## Test in the simulator

1. Activate the course setup.
2. Start the model:
   ```bash
   python TestSimulation.py
   python TestSimulation.py --model outputs/best_model.h5 --speed 12
   ```
   Wait for `Waiting for the simulator on port 4567 ...`.
3. Open the simulator with the same settings, pick the same track, then **Autonomous Mode**.

`--speed` is the top speed (default 10 mph). Go slower if the car wobbles in sharp turns.

## Approach

**Balancing.** Most frames are straight driving (steering 0), so the model would learn to always go straight. We split the angles into 31 bins and keep at most 1000 frames per bin.

**Augmentation.** Each training image can get a pan (up to 10%), zoom (up to 1.3x), rotation (up to 5 degrees), brightness change (x0.4 to x1.2) and horizontal flip. Each one has a 50% chance. A flip also flips the sign of the steering angle. Validation images stay as they are.

**Preprocessing.** Crop rows 60 to 135 (road only), convert to YUV, apply a 3x3 Gaussian blur, resize to 200x66, and divide by 255. Training and the simulator use the same function.

**Batching.** The generator loads one batch at a time, so the data doesn't need to fit in memory.

**Model.** The Nvidia CNN from Figure 7: 5 conv layers (24, 36 and 48 filters of 5x5 with stride 2, then two layers of 64 filters of 3x3), dense layers of 100, 50 and 10, and 1 output. ELU, Adam (learning rate 0.0001), MSE loss, about 252,000 parameters. Figure 7 shows 1164 after Flatten, but our last conv layer outputs 1x18x64 = 1152 values, so we use 1152.

**Driving.** `TestSimulation.py` gets each frame on port 4567, predicts the steering angle, and sends throttle as `1 - speed / max_speed`, so the car slows down near the top speed.

## Problems we hit

| Problem | Fix |
|---|---|
| The CSV saves full image paths from the computer that recorded it. | We keep only the file name and look for it in the `IMG/` folder next to the CSV. |
| Most frames have steering 0, so the model leans toward driving straight. | Balancing with a cap per bin. |
| Track 1 has mostly left turns. | Laps in both directions, plus random flips. |
| New Socket.IO versions connect, but the car doesn't move. | We pinned `python-socketio==4.2.1` and `python-engineio==3.8.2.post1`, the course versions. |
| A model saved in TensorFlow 2.22 won't load in 2.3, and the instructor's `TestSimulation.py` crashes on NumPy 2. | We train the final model in the course setup. |
| Our preprocessing could drift from the instructor's script. | Same steps and the same resize. A test checks that they match. |
| `imgaug` doesn't work with NumPy 2. | We wrote the augmentations with OpenCV and NumPy. |
