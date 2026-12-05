"""Clean Cynthia's Dec 4 recordings into data/cynthia_clean/.

The raw folders in data/cynthia/ stay untouched. Each output folder gets a
cleaned driving_log.csv and a copy of only the centre-camera images it uses.

Rules (row numbers are 0-based lines of each raw driving_log.csv):
- forward: drop 1426-1504 (drove onto the grass and stopped) and 5690-end
  (drifted onto the grass when the recording ended).
- forward, reverse: drop frames under 1 mph (car standing still).
- recovery: the log is split into clips at time gaps over 1 s. Drop the clips
  starting at 176 and 684 (they barely steer back). In the clip starting at
  1281 keep only 1309-1329 (the part that steers from the grass back to the
  road). In every clip, drop the frames before the first steering input
  (sitting at the curb with steering 0).

    python scripts/clean_cynthia.py
"""

from __future__ import annotations

import csv
import datetime
import re
import shutil
from pathlib import Path

RAW = Path("data/cynthia")
OUT = Path("data/cynthia_clean")


def read(name):
    with open(RAW / name / "driving_log.csv", newline="") as f:
        return list(csv.reader(f))


def stamp(row):
    pattern = r"center_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)"
    g = list(map(int, re.search(pattern, row[0]).groups()))
    return datetime.datetime(*g[:6], g[6] * 1000)


def lap_rows(name, drop_ranges):
    rows = read(name)
    keep = []
    for i, r in enumerate(rows):
        if any(a <= i <= b for a, b in drop_ranges):
            continue
        if float(r[6]) < 1:
            continue
        keep.append(r)
    return rows, keep


def recovery_rows():
    rows = read("recovery")
    ts = [stamp(r) for r in rows]
    starts = [0] + [i for i in range(1, len(rows))
                    if (ts[i] - ts[i - 1]).total_seconds() > 1]
    clips = [(a, b - 1) for a, b in zip(starts, starts[1:] + [len(rows)])]
    keep = []
    for a, b in clips:
        if a in (176, 684):
            continue
        if a == 1281:
            a, b = 1309, 1329
        first = next((i for i in range(a, b + 1)
                      if float(rows[i][3]) != 0), None)
        if first is not None:
            keep.extend(rows[first:b + 1])
    return rows, keep


def write(name, rows):
    dest = OUT / name
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "IMG").mkdir(parents=True)
    for r in rows:
        image = r[0].strip().replace("\\", "/").split("/")[-1]
        src = RAW / name / "IMG" / image
        shutil.copy2(src, dest / "IMG" / src.name)
    with open(dest / "driving_log.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    fwd_raw, fwd = lap_rows("forward", [(1426, 1504), (5690, 10**9)])
    rev_raw, rev = lap_rows("reverse", [])
    rec_raw, rec = recovery_rows()
    # self-check: the crash frames and the dropped clips are gone
    kept = {r[0] for r in fwd}
    assert fwd_raw[1460][0] not in kept and fwd_raw[1000][0] in kept
    assert rec_raw[190][0] not in {r[0] for r in rec}
    parts = [("forward", fwd_raw, fwd), ("reverse", rev_raw, rev),
             ("recovery", rec_raw, rec)]
    for name, raw, rows in parts:
        write(name, rows)
        print(f"{name}: {len(raw)} -> {len(rows)} frames")
