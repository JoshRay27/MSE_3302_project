# Vision-Based Rock-Paper-Scissors-Minus-One Robot

A mechatronic system that plays **Rock-Paper-Scissors-Minus-One (RPS-1)** against a human. A camera and a PyTorch CNN read the opponent's two hands, a game-theory solver picks which of the robot's hands to withdraw, and ESP32-driven servo hands and DC-motor actuators carry out the move.

Course project for MSE 3302B (Sensors and Actuators), Western University, Winter 2026.

<!-- Screenshot suggestion: add docs/robot.jpg (the physical build) and docs/live_demo.gif (webcam classification) and uncomment:
![Robot hands](docs/robot.jpg)
![Live classification](docs/live_demo.gif)
-->

## How it works

In RPS-1 each player shows a gesture on **both** hands, then withdraws one. The remaining hands decide the round.

1. **Robot shows two gestures.** The PC picks two different gestures and the servo hands form them.
2. **Vision reads the opponent.** A webcam frame is preprocessed and classified by a CNN into rock, paper or scissors for each of the opponent's hands.
3. **Game theory picks a hand.** `choose_hand()` builds the 2×2 payoff matrix, plays a dominant strategy if one exists, and otherwise samples from the **mixed-strategy Nash equilibrium**.
4. **Actuators execute.** The decision is sent over serial (115200 baud) to an ESP32, which drives encoder-feedback DC motors to pull back the chosen hand.

## Tech stack

Python · PyTorch · OpenCV · YOLOv8 (Ultralytics) · scikit-learn · ESP32 / Arduino (C++) · PWM motor control · quadrature encoders · servo control · pySerial · NVIDIA Jetson Nano

## Repository layout

| Path | What it contains |
| --- | --- |
| `comms_vision.py` | Main game loop: gesture selection, vision call, Nash-equilibrium decision, serial commands |
| `get_photo.py`, `Camera.py`, `Camera_windows.py` | Webcam capture and live inference (Jetson Nano / Windows) |
| `visionPreprocess.py`, `dataset.py` | Hand cropping and image preprocessing, PyTorch dataset |
| `train.py`, `training.py` | CNN training (3 classes: rock, paper, scissors) |
| `models/` | SimpleCNN, deeper CNN, PyTorch linear SVM and random-forest baselines |
| `R_P_C/R_P_C.ino` | ESP32 firmware for the five-servo robot hand gestures |
| `arm/arm.ino` | ESP32 firmware for the encoder-feedback DC-motor actuators |
| `arm/game/game.ino` | C version of the RPS-1 decision logic |
| `MSE3302B_FW25_Project_v2.ipynb` | Project report notebook |

## Getting started

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Train the classifier** with images arranged as `data/<class>/*.jpg`:

```bash
python train.py
```

**Play a game** with the ESP32 connected (update the serial port in `comms_vision.py` first, for example `COM3` or `/dev/ttyUSB0`):

```bash
python comms_vision.py
```

**Flash the firmware** by opening `R_P_C/R_P_C.ino` and `arm/arm.ino` in the Arduino IDE with the ESP32 board package and the Adafruit NeoPixel library installed.

## Author

**Joshua Ray** · Mechatronic Systems Engineering & Computer Science, Western University · [joshray.ca](https://joshray.ca) · [LinkedIn](https://www.linkedin.com/in/josh-ray-999557232)
