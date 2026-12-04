"""Settings used by the whole project.

Training and the simulator both read from here, so the model always gets
images prepared the same way.
"""

# Columns in driving_log.csv. The simulator doesn't write a header row.
CSV_COLUMNS = [
    "center", "left", "right", "steering", "throttle", "brake", "speed",
]

# Preprocessing (project PDF section 5, Figure 6).
# Simulator images are 160 x 320. Rows 60 to 135 keep the road and cut the
# sky at the top and the hood of the car at the bottom.
CROP_TOP = 60
CROP_BOTTOM = 135
# Size the Nvidia model takes in.
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 66
IMAGE_CHANNELS = 3
INPUT_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
GAUSSIAN_KERNEL = (3, 3)

# Balancing the data (project PDF section 4, Figure 5).
HIST_BINS = 31  # odd number, so the middle bin sits right on 0 (straight)
SAMPLES_PER_BIN = 1000  # the max per bin, the line in Figure 5

# Augmentation (project PDF section 4).
# Each change has this chance of being used on an image, so only some of the
# training images get changed.
AUGMENT_PROBABILITY = 0.5

# Training
BATCH_SIZE = 100
EPOCHS = 10
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 200
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Driving in the simulator
MAX_SPEED = 10.0  # mph, the throttle goes down as the car gets close to this
SERVER_PORT = 4567  # the port the simulator connects to
