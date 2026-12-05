# Gotchas

Errors we hit, the exact message, and the fix. Add one when something takes
you over 15 minutes.

## The car connects but never moves

The simulator only talks to old Socket.IO versions. Newer `python-socketio` or
`python-engineio` connect with no error, but the car just sits there.
**Fix:** never upgrade those two. We use socketio 4.2.1 and engineio 3.8.2.post1.

## Model from TensorFlow 2.22 won't load in 2.3

`ValueError: ('Unrecognized keyword arguments:', dict_keys(['batch_shape', 'optional']))`
**Fix:** train the final model with `requirements.txt`.

## The given TestSimulation.py crashes on NumPy 2

`TypeError: only 0-dimensional arrays can be converted to Python scalars`
on the line `float(model.predict(image))`.
**Fix:** run it with `requirements.txt` (NumPy 1.18), not the Mac setup.

## Loss saved as "mse" (Mac setup only)

In TensorFlow 2.22, `load_model("model.h5")` fails with
`Could not deserialize 'keras.metrics.mse'`. Our `TestSimulation.py` gets around
it with `compile=False`. TensorFlow 2.3 loads the file fine.

## Image paths in the CSV are full paths

`driving_log.csv` saves full paths from the computer that recorded it.
`load_driving_log` keeps only the file name and looks in the `IMG/` folder next
to the CSV, so anyone's recording works. Put each recording in its own folder
under `data/`.

## BGR vs RGB

`cv2.imread` gives BGR, but the simulator sends RGB. `load_image` converts to
RGB so training and driving see the same colors. Always load images with it.

## Python 3.8 isn't installed

Run `uv python install 3.8`, then `uv venv --python 3.8 .venv`.

## Mac simulator won't open ("Launch failed", error 111)

The Term 1 Mac zip loses the program's executable permission. On Apple
Silicon it also needs Rosetta (it's an Intel app).
**Fix:** `chmod +x beta_simulator_mac.app/Contents/MacOS/beta_simulator_mac`,
then open the app. The `xattr -cr` step is only needed if the zip was
downloaded with a browser.

## Two recordings end up in one CSV

Recording into a folder that already has a `driving_log.csv` adds to it.
**Fix:** use a new empty folder for each recording, or split the rows by
the time in the image file names (gaps of more than 2 seconds).

## `str | None` crashes on Python 3.8

`TypeError: unsupported operand type(s) for |: 'type' and 'type'`
Python 3.8 only allows `X | Y` in type hints, and only because each file
starts with `from __future__ import annotations`. Anywhere it actually runs,
like a type alias at module level, it crashes. The Mac setup (Python 3.11)
doesn't catch this.
**Fix:** use `typing.Union[X, Y]` / `typing.Optional[X]` outside annotations.

## The Term 1 simulator crashes right after Play

On a Windows Insider build (10.0.26300) `beta_simulator.exe` (Term 1, Version
2) closes about 5 seconds after Play, every time, with no error on screen. The
Windows event log shows `APPCRASH`, exception `0xc0000005` at offset
`0x0000000000e40ee3`. `-force-d3d9` didn't help.
**Fix:** use the Version 1 Windows 64-bit build from the same Udacity repo
(`simulator-windows-64.zip`, Nov 2016). It runs, and Autonomous mode works with
our `TestSimulation.py`.

