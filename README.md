# Face Tracking

Real-time face, hand and expression tracking from a webcam, built with [MediaPipe](https://github.com/google/mediapipe), OpenCV and [cvzone](https://github.com/cvzone/cvzone).

It started as the vision system for a robot head: an Arduino with pan/tilt servos that turned to follow your face, plus a third servo for the jaw. The newer scripts run on the computer alone and add expression and emotion detection.

![tests](https://github.com/LahavPelts/facetraking/actions/workflows/tests.yml/badge.svg)

<!-- Demo: record face_hand_emotion_tracking.py running, save it as assets/demo.gif, then uncomment the next line. -->
<!-- ![Face, hand and emotion tracking](assets/demo.gif) -->

## What's inside

| Script | What it does |
|---|---|
| `face_hand_emotion_tracking.py` | The most complete version: face box, 52 expression scores, hand landmarks for up to 2 hands, and an emotion label (Happy, Sad, Angry, Surprised, Disgusted, Neutral) that also colors the face box |
| `expression_tracking.py` | Face tracking with a smoothed offset from the center, plus expression scores (smile, brow raise, mouth open, eyes closed…) |
| `tracking.py` | Face tracking with a crosshair showing how far the face is from the center (`dx`, `dy`): the numbers that used to drive the servos |
| `main.py` | Face and hand tracking in one frame with an FPS counter: marks the face center and reads the thumb-tip position, the starting point for controlling the head |
| `trackingwiththreads.py` | Sends the face position to the Arduino over serial, on a separate thread so the video stays smooth |
| `Facemeshmodule.py`, `HandtrackingModule.py`, `FacedetectionModule.py` | Reusable detector classes: 468-point face mesh, hand landmarks, face boxes |
| `mesh.py` | Minimal face mesh demo using cvzone |
| `servo_link.py` | The message format between the computer and the Arduino |
| `Arduino_Code/` | The servo sketch: reads positions over serial and moves the vertical (pin 10), horizontal (pin 9) and jaw (pin 6) servos |

The emotion label is a rule-based estimate from the expression scores, not a trained emotion classifier, so treat it as a fun approximation.

## How it works

1. Grab a frame from the webcam with OpenCV.
2. MediaPipe finds the face (box, 468-point mesh, or 52 "blendshape" expression scores) and the hands (21 landmarks each).
3. The scripts compute what they need from that: the face's offset from the center, smoothed so it doesn't jitter; which expression scores are high; and which emotion they add up to.
4. The results are drawn on the video, or sent to the Arduino over serial to move the servos.

## Setup

You need **Python 3.9–3.12** (MediaPipe's older API, used by most scripts, isn't available for newer Python versions).

```
git clone https://github.com/LahavPelts/facetraking.git
cd facetraking
python -m venv env
```

Activate the environment (**Windows:** `env\Scripts\activate`, **macOS/Linux:** `source env/bin/activate`), then:

```
pip install -r requirements.txt
```

The face and hand model files are included, and the expression scripts download them again automatically if they're missing.

## Running

```
python face_hand_emotion_tracking.py   # face + hands + expressions + emotion
python expression_tracking.py          # face + expressions
python tracking.py                     # face + center offset
python main.py                         # face + hands together
python Facemeshmodule.py               # face mesh only
python HandtrackingModule.py           # hands only
python trackingwiththreads.py          # face tracking that drives the Arduino
```

Press **q** to quit.

- **Camera:** most scripts use your default webcam. `mesh.py` and `trackingwiththreads.py` use camera `1`, so change it to `0` if you only have one.
- **Arduino:** `trackingwiththreads.py` expects the board on `COM4` at 9600 baud. Change the port to match yours, and upload `Arduino_Code/Arduino_Code.ino` first.

## Tests

```
pip install pytest
python -m pytest
```

The tests check that every detector loads and runs on a blank frame. They don't need a webcam, so they run on every push and catch a library update that breaks the scripts.
