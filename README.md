# Self-Driving Car Simulation with a CNN (CVI620 Final Project)

A convolutional neural network learns to steer a car in the Udacity / Nvidia
self-driving car simulator. It looks only at the image from the car's front
(centre) camera and predicts the steering angle that keeps the car on the road.
This approach is called *behavioural cloning*: we drive the car ourselves, record
what the camera saw and how we steered, and train the network to copy us.

**Team:** Artemii Fridriksen, Leo Atienza, Cynthia Salazar

---

## 1. Project structure

```
.
├── train.py                  # loads data, balances, trains, plots, saves model.h5
├── TestSimulation.py         # connects the trained model to the simulator
├── requirements.txt          # course environment (Python 3.8, TensorFlow 2.3)
├── requirements-macos.txt    # Apple Silicon coding/tests environment
├── selfdriving/              # the pipeline, one module per assignment step
│   ├── config.py             # all constants (crop rows, image size, batch size ...)
│   ├── data.py               # read driving_log.csv, steering histogram, balancing
│   ├── augmentation.py       # random pan / zoom / rotate / brightness / flip
│   ├── preprocessing.py      # crop, YUV, Gaussian blur, resize 200x66, normalise
│   ├── batching.py           # batch generator used during training
│   ├── model.py              # Nvidia CNN (Figure 7)
│   └── plots.py              # figures for the report
├── scripts/
│   └── make_synthetic_data.py  # fake recording for testing the code without the simulator
├── tests/
│   └── test_pipeline.py      # quick checks of every pipeline step
├── AGENTS.md                 # team memory: start here
├── docs/memory/              # shared facts, decisions, to-do list, gotchas
├── course/                   # instructor's TestSimulation.py and package_list.txt, unchanged
├── data/                     # recorded simulator data (git-ignored, not committed)
└── outputs/                  # figures, history.csv and best_model.h5 from training
```

| Assignment section | Where it is implemented |
|---|---|
| 3. Data collection output (`driving_log.csv`, `IMG/`) | `selfdriving/data.py` → `load_driving_log`, `load_datasets` |
| 4. Reviewing and balancing (histogram, Figure 5) | `selfdriving/data.py` → `balance_data`, `plot_steering_histogram` |
| 4. Data augmentation | `selfdriving/augmentation.py` |
| 5. Preprocessing | `selfdriving/preprocessing.py` |
| 6. Batching | `selfdriving/batching.py` |
| 7. Model, training graphs, saving | `selfdriving/model.py`, `train.py`, `selfdriving/plots.py` |
| 8. Testing in the simulator | `TestSimulation.py` |

---

## 2. Environment setup

There are two environments. Train the final model and run the simulator in the
**course environment**; the Mac one is only for writing code.

| File | Python | TensorFlow | Use it for |
|---|---|---|---|
| `requirements.txt` | 3.8 | 2.3 (same as the instructor's `package_list.txt`) | training the final `model.h5`, driving in the simulator (Windows / Linux / Intel Mac) |
| `requirements-macos.txt` | 3.11 | 2.22 | coding and running the tests on an Apple Silicon Mac (TensorFlow 2.3 has no M-series build) |

Why it matters: a `model.h5` saved by TensorFlow 2.22 does not load in
TensorFlow 2.3, and the instructor's `TestSimulation.py` only runs on the old
NumPy that comes with TensorFlow 2.3. Training in the course environment means
our model works with both our `TestSimulation.py` and the instructor's.

**Course environment (Windows, PowerShell)**

If Python 3.8 is not installed, the easiest way to get it is
[uv](https://docs.astral.sh/uv/) (`uv python install 3.8`), or install 3.8 from
python.org.
```powershell
uv venv --python 3.8 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
Without uv: `py -3.8 -m venv .venv`, activate it, then `pip install -r requirements.txt`.
On Linux or an Intel Mac, activate with `source .venv/bin/activate` instead.

**Apple Silicon Mac (coding and tests only)**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
```

Check that everything works (takes about 15 seconds, no simulator needed):
```bash
python -m pytest -q
```

> **Important:** never upgrade `python-socketio` or `python-engineio`. The
> simulator uses an old version of the Socket.IO protocol, and newer packages
> connect without errors but the car never moves.

---

## 3. Collecting data in the simulator

1. Download the simulator for your system from the Udacity
   [`self-driving-car-sim`](https://github.com/udacity/self-driving-car-sim)
   releases page (Term 1 build) and unzip it.
   - Windows: run `beta_simulator.exe`.
   - macOS: open the `.app`. If macOS says the app is damaged or cannot be
     opened, run `xattr -cr <path-to-the-app>` once in Terminal and try again.
2. In the configuration window choose **640 x 480**, **Fastest**, **Windowed**, then **Play**.
3. Pick the **left track** and click **TRAINING MODE**.
4. Click the **record** button (top right), choose an empty folder, e.g.
   `data/track1_forward`, then click record again to start.
5. Drive about **5 laps forward**, staying in the centre of the road. Steer with
   the mouse for smooth angles.
6. Stop recording, start a new recording into another folder
   (e.g. `data/track1_reverse`), turn the car around and drive **5 laps in the
   opposite direction**. This balances left and right turns.

Each folder will contain `driving_log.csv` and an `IMG/` folder. The CSV columns
are `center, left, right, steering, throttle, brake, speed`; we only use the
centre image and the steering angle.

Recordings from several team members can be combined: put each in its own
folder under `data/` and pass all of them to `train.py`. The image paths stored
in the CSV are rewritten automatically, so data recorded on Windows works on
macOS and the other way round.

---

## 4. Training

```bash
python train.py --data data/track1_forward data/track1_reverse
```

Useful options (defaults in `selfdriving/config.py`):

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 10 | passes over the data |
| `--steps-per-epoch` | 300 | training batches per epoch |
| `--batch-size` | 100 | images per batch |
| `--samples-per-bin` | 1000 | cap per steering bin when balancing |
| `--learning-rate` | 0.0001 | Adam learning rate |
| `--dropout` | 0.0 | dropout before the dense layers (try 0.3 if the model overfits) |
| `--patience` | 0 (off) | stop early if validation loss stops improving |

What you get:

- `model.h5` – the final model, used by `TestSimulation.py`
- `outputs/best_model.h5` – the epoch with the lowest validation loss
- `outputs/steering_before_balancing.png`, `outputs/steering_after_balancing.png` – Figure 5 histograms
- `outputs/train_valid_split.png` – steering distribution of both splits
- `outputs/preprocessing_steps.png`, `outputs/augmentation_examples.png` – sample images
- `outputs/training_history.png`, `outputs/history.csv` – training vs validation loss

**Reading the training graph:** both curves should go down and level off close
to each other. If validation loss starts rising while training loss keeps
falling, the model is overfitting: use the best checkpoint, add `--dropout 0.3`,
or record more data. If both stay high, train longer or record smoother laps.

To test the code without the simulator:
```bash
python scripts/make_synthetic_data.py --out data/synthetic --frames 1500
python train.py --data data/synthetic --epochs 3 --steps-per-epoch 40 --validation-steps 10 \
    --samples-per-bin 200 --model-path outputs/smoke/model.h5 --output-dir outputs/smoke
```
The synthetic images are only for checking that the code runs; they will not
produce a model that can drive.

---

## 5. Testing in the simulator

1. Activate the course environment (`requirements.txt`) used for training.
2. Start the model server:
   ```bash
   python TestSimulation.py                      # uses model.h5
   python TestSimulation.py --model outputs/best_model.h5 --speed 12
   ```
   Wait for `Waiting for the simulator on port 4567 ...`.
3. Start the simulator with the same settings as for data collection, choose the
   same track and click **AUTONOMOUS MODE**.
4. The terminal prints the predicted steering, throttle and speed for every frame
   and the car drives itself. Record the screen for the submission.

`--speed` sets the target top speed (default 10 mph). Lower speeds are more
forgiving if the car wobbles in sharp curves.

---

## 6. Approach

**Balancing (section 4).** Most of a recorded lap is straight driving, so the
steering angle is 0 in a large share of frames. A network trained on that learns
to predict ~0 and leaves the road in curves. We split the angles in [-1, 1] into
31 bins (an odd number, so one bin is centred on 0) and randomly keep at most
1000 frames per bin. The turning frames are all kept, which gives the shape in
Figure 5.

**Augmentation (section 4).** Each training image goes through five random
transforms, each applied independently with probability 0.5: pan (shift up to
10 %), zoom (up to 1.3x), rotation (up to ±5°), brightness (×0.4 to ×1.2) and
horizontal flip. When an image is flipped, its steering angle is multiplied by
-1. Augmentation happens on the fly inside the batch generator, so the model
sees a new variation of each image every epoch. Validation images are never
augmented.

**Preprocessing (section 5).** Crop rows 60–135 (road only, Figure 6), convert
RGB to YUV, apply a 3×3 Gaussian blur, resize to 200×66 and divide by 255. The
same `preprocess` function is used during training and in `TestSimulation.py`,
so the model always sees images prepared in the same way.

**Batching (section 6).** `batch_generator` loads only one batch of images from
disk at a time, so the dataset does not need to fit in memory.

**Model (section 7).** The Nvidia architecture from Figure 7: five convolutional
layers (24, 36 and 48 filters of 5×5 with stride 2, then two layers of 64
filters of 3×3), then dense layers of 100, 50 and 10 neurons and one output
neuron for the steering angle. ELU activations, Adam optimiser with learning rate
0.0001, mean squared error loss. About 252 000 parameters. Figure 7 labels the
flattened layer "1164 neurons"; with a 66×200 input the last convolution outputs
1×18×64 = 1152 values, which is what the model actually uses.

**Driving (section 8).** `TestSimulation.py` runs a Socket.IO server on port
4567. For every frame the simulator sends, it decodes the image, preprocesses
it, predicts the steering angle and sends back steering plus a throttle of
`1 - speed / max_speed`, so the car accelerates when slow and eases off near the
target speed.

---

## 7. Challenges and how we solved them

| Challenge | Solution |
|---|---|
| The CSV stores absolute image paths from the computer that recorded the data (often Windows paths), so it breaks on any other machine. | `load_driving_log` keeps only the file name and looks it up in the `IMG/` folder next to the CSV. |
| Most frames have steering = 0, which biases the model towards driving straight. | Histogram-based balancing with a cap per bin (`balance_data`). |
| Track 1 has mostly left turns. | Recording laps in both directions, plus random horizontal flips with reversed steering. |
| The simulator only talks to old Socket.IO servers; new versions connect but the car does not move. | Pinned `python-socketio==4.2.1` and `python-engineio==3.8.2.post1` (the course versions). Checked with a test client that sends the same telemetry messages as the simulator. |
| A `model.h5` saved by TensorFlow 2.22 does not load in TensorFlow 2.3 (`Unrecognized keyword arguments: batch_shape`), and the instructor's `TestSimulation.py` crashes on NumPy 2. | The final model is trained in the course environment (Python 3.8, TensorFlow 2.3). The Apple Silicon environment is kept only for coding, because TensorFlow 2.3 has no M-series build. |
| Our preprocessing could drift from the instructor's `TestSimulation.py`. | Same steps and the same default resize interpolation, so the model sees identical images in both scripts. |
| The `imgaug` library often used for this project does not work with NumPy 2 (our Mac environment). | Wrote the augmentations with OpenCV and NumPy (`selfdriving/augmentation.py`). |
| Training and driving could prepare images differently, which breaks the model silently. | One shared `preprocess` function and one `config.py` for both scripts. |
