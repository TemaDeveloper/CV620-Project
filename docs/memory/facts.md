# Facts

Checked on Blackboard on 2026-12-01 unless it says otherwise.

## Deadline

- **Due Mon 2026-12-07, 11:59 PM EST.** No attempts after that.
- Group submission, 3 attempts, worth 12.5 points. Someone saved a draft of
  attempt 1 on 2026-11-13.
- Presentation date: **"TBD"** on Blackboard. No extensions.
- **Only one of us submits.** Upload limit is 2,560 MB.
- The project PDF is in `course/Final_Project.pdf`.

## What we hand in (Blackboard and the project PDF, section 9)

1. All Python scripts: preprocessing, training, testing, augmentation.
2. A screen recording of the final model driving in the simulator.
3. The Git repo, with a commit history that shows what each person did and a
   clean project layout.
4. Docs: our approach, problems we hit and how we fixed them, and how to run
   it (setup, dependencies, how to start training and testing).

## Notes from the project PDF

- Section 8 says to test the model in the same environment we set up at the
  start, because other library versions can break the simulator.
- Figure 5 shows the cap at 1000 frames per bin. Our default matches.
- Figure 7 shows a 1164-neuron layer between Flatten and the 100-neuron layer.
  Our model goes straight from Flatten (1152) to 100. The same figure shows the
  last conv layer as 64@1x18, which is 1152 values, so the 1164 seems to come
  from the original Nvidia paper figure. **We need to decide this as a team:**
  keep our model and explain it, or add a Dense(1164) layer.
- Simulator settings in Figure 1: 640 x 480, Fastest, Windowed. Use the left
  track.

## Team ("New Group 3")

| Name | GitHub | Computer |
|---|---|---|
| Artemii Fridriksen | TemaDeveloper (owns the repo) | Mac, Apple Silicon |
| Leo Atienza | Leo-Atienza | Windows 11, RTX 3050 Ti |
| Cynthia Salazar Benavides | CynthiaSalazarB | Windows 11, RTX 3050 Ti (trains on CPU, conda env) |

Instructor: Ellie Azizi.

## Course files (Blackboard, Labs and Assignments)

- `TestSimulation.py`, saved as `course/TestSimulation_instructor.py`. It loads
  `model.h5` from the folder you run it in, uses port 4567 and `maxSpeed = 10`,
  and sets throttle to `1 - speed / maxSpeed`. It preprocesses like this: crop
  `[60:135]`, RGB to YUV, 3x3 Gaussian blur, resize to 200x66 (default
  interpolation), divide by 255.
- `package_list.txt`, saved as `course/package_list.txt`. Conda list for
  Windows: Python 3.8.12, TensorFlow 2.3.0, numpy 1.21.2, python-socketio
  4.2.1, python-engineio 3.8.2.post1, eventlet 0.25.1, flask 1.1.2, imgaug 0.4.0.
- Simulator: https://github.com/udacity/self-driving-car-sim (Term 1).
- `Final_Project_Evaluation_Rubric.pdf`, saved as
  `course/Final_Project_Evaluation_Rubric.pdf`: 8 criteria. It doesn't give weights.

## Rubric

1. **Data Preprocessing**: balancing, augmentation, normalization.
2. **Model Architecture and CNN Design**: the network from the project PDF.
3. **Training Process and Evaluation**: little overfitting, a validation set,
   and training graphs we explain well.
4. **Simulation Performance**: the car drives steadily in the simulator.
5. **Code Structure and Readability**: clean, modular, PEP 8.
6. **Version Control and Teamwork**: commit history shows what each person did.
7. **Documentation**: what the project is, setup, problems we hit and how we
   fixed them.
8. **Originality, Understanding, and Presentation**: every member understands
   the work, plus the final presentation.

## Model and data (from our code, still to check against the project PDF)

- Input 66x200x3. Nvidia CNN: conv 24, 36, 48 (5x5, stride 2), conv 64, 64
  (3x3), dense 100, 50, 10, 1. ELU, Adam 1e-4, MSE. Flatten is 1152 (the
  figure says 1164).
- Data: center camera and steering only. 31-bin histogram with a cap per bin.
  80/20 train/validation split.
- On Leo's laptop CPU, one batch of 100 takes about 0.2 s. A full run
  (10 epochs x 300 steps) takes about 10 minutes, so we don't need a GPU.
