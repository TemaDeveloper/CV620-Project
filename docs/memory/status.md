# Status

Last updated 2026-12-01 by Leo. "(suggested)" means nobody has said yes yet.
Put your name on a task when you take it.

## Done

- [x] Pipeline: data loading, balancing, augmentation, preprocessing,
      batches, Nvidia model, training script with plots (Artemii)
- [x] `TestSimulation.py`, fake data for tests, 7 tests, README (Artemii)
- [x] Tested the course setup on Windows: tests, training and both simulator
      scripts work on Python 3.8 and TensorFlow 2.3 (Leo, PR #1)
- [x] Shared memory: `AGENTS.md` and `docs/memory/` (Leo)

## Do these first

- [ ] Add Cynthia to the GitHub repo (Artemii, he owns it)
- [ ] Review and merge PR #1 (Artemii or Cynthia)
- [ ] Read the full project PDF in the Blackboard attempt and add the
      submission and presentation details to `facts.md` (anyone)
- [ ] Ask the instructor for the presentation date, what to submit, and
      whether the rubric criteria count equally (anyone)

## Data and model

- [ ] Download the simulator and connect in Autonomous mode. So far only a
      fake client has been tested (Leo, suggested)
- [ ] Record track 1: about 5 laps forward and 5 in reverse, steering with the
      mouse. Share it as a zip on Drive or OneDrive. Never commit `data/`
      (Artemii, suggested)
- [ ] Train v1 with `requirements.txt` and check the plots in `outputs/` (Leo, suggested)
- [ ] Test v1 in the simulator and note where the car leaves the road
- [ ] Fix the bad spots: record recovery clips, lower the zero-steering cap,
      try `--dropout 0.3` if validation loss goes up, lower `--speed`
- [ ] Final model drives a full lap without leaving the road
- [ ] Commit the final `model.h5` and the `outputs/` figures

## What we hand in

- [ ] Screen recording of a full lap in Autonomous mode (Game Bar `Win+G` or OBS)
- [ ] README results section: final figures and what they show (Cynthia, suggested)
- [ ] README section on who did what
- [ ] A test for the simulator server in `tests/`. The README says we checked
      it with a test client, but that test isn't in the repo (Cynthia, suggested)
- [ ] Slides. Each of us presents and can explain our own part
- [ ] Submit on Blackboard well before Mon 2026-12-07, 11:59 PM EST (one of us)

## Teamwork

All 7 commits on `main` are Artemii's and have the same timestamp. The rubric
grades each person's commits, so Leo and Cynthia need their own commits through
PRs. Don't squash or rewrite each other's commits.
