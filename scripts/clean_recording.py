"""Make a cleaned copy of simulator recordings (off-road and stopped frames
removed). The original recording is never changed.

    python scripts/clean_recording.py data/track1_forward data/track1_reverse \
        --out data/clean

For every input folder this writes ``<out>/<folder name>/`` with:
  driving_log.csv   only the kept rows (same columns as the simulator's)
  IMG/              only the centre-camera images of the kept rows
  cleaning.txt      what was removed and why

Train on the cleaned folders the usual way:
    python train.py --data data/clean/track1_forward data/clean/track1_reverse

See selfdriving/cleaning.py for how off-road frames are detected.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Let `python scripts/clean_recording.py` import the selfdriving package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfdriving import cleaning, config  # noqa: E402


def image_name(recorded_path: str) -> str:
    return recorded_path.strip().replace("\\", "/").split("/")[-1]


def clean_folder(src: Path, out_root: Path, margin: int) -> str:
    log = pd.read_csv(src / "driving_log.csv", header=None,
                      names=config.CSV_COLUMNS)
    names = [image_name(p) for p in log["center"]]

    offroad = np.zeros(len(log), dtype=bool)
    for i, name in enumerate(names):
        image = cv2.imread(str(src / "IMG" / name))
        if image is None:
            raise FileNotFoundError(src / "IMG" / name)
        offroad[i] = cleaning.is_offroad(image)

    keep = cleaning.keep_mask(offroad, log["speed"].to_numpy(), margin)
    summary = cleaning.summarize(log, offroad, keep)

    dst = out_root / src.name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "IMG").mkdir(parents=True)
    for name in np.array(names)[keep]:
        shutil.copy2(src / "IMG" / name, dst / "IMG" / name)
    # Keep the simulator's format: no header row.
    log[keep].to_csv(dst / "driving_log.csv", header=False, index=False)

    stopped = log["speed"].astype(float) < cleaning.MIN_SPEED
    report = (
        f"Cleaned copy of {src.name}\n{summary}\n"
        f"Removed: {int(offroad.sum())} off-road frames, "
        f"{margin} frames either side of each off-road stretch, "
        f"and {int(stopped.sum())} frames below {cleaning.MIN_SPEED} mph "
        "(some overlap).\n"
        "Only centre-camera images are copied; the left/right columns in "
        "driving_log.csv are unused by train.py.\n")
    (dst / "cleaning.txt").write_text(report)
    return f"{src.name}: {summary}"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+",
                   help="recording folders (driving_log.csv + IMG/)")
    p.add_argument("--out", default="data/clean",
                   help="where the cleaned copies go (default data/clean)")
    p.add_argument("--margin", type=int, default=cleaning.MARGIN_FRAMES,
                   help="frames dropped either side of off-road stretches")
    args = p.parse_args()

    out_root = Path(args.out)
    for folder in args.folders:
        src = Path(folder).resolve()
        if src == (out_root / src.name).resolve():
            sys.exit(f"--out would overwrite the original {folder}")
        print(clean_folder(src, out_root, args.margin))
    print(f"Cleaned copies are in {out_root}/")


if __name__ == "__main__":
    main()
