"""Shared constants for the whole pipeline.

Training and inference both import from here, so the image the model sees in
the simulator is preprocessed exactly like the images it was trained on.
"""

# --- Simulator CSV layout (driving_log.csv has no header row) ---------------
CSV_COLUMNS = [
    "center", "left", "right", "steering", "throttle", "brake", "speed",
]

# --- Preprocessing (assignment section 5, Figure 6) ------------------------
# Raw simulator frames are 160 x 320. Rows 60..135 keep the road and drop the
# sky/trees above and the car bonnet below.
CROP_TOP = 60
CROP_BOTTOM = 135
# Nvidia model input size (width, height) as cv2.resize expects it.
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 66
IMAGE_CHANNELS = 3
INPUT_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
GAUSSIAN_KERNEL = (3, 3)

# --- Dataset balancing (assignment section 4, Figure 5) --------------------
HIST_BINS = 31  # odd, so one bin is centred exactly on 0.0 (straight driving)
SAMPLES_PER_BIN = 1000  # the cap drawn as the horizontal line in Figure 5

# --- Augmentation (assignment section 4 "Data Augmentation") ---------------
# Each transform is applied independently with this probability, so only a
# random portion of training images is changed, never the whole set.
AUGMENT_PROBABILITY = 0.5

# --- Training defaults -----------------------------------------------------
BATCH_SIZE = 100
EPOCHS = 10
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 200
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# --- Simulator driving -----------------------------------------------------
MAX_SPEED = 10.0  # mph; throttle eases off as the car approaches this speed
SERVER_PORT = 4567  # the port the Udacity simulator connects to
