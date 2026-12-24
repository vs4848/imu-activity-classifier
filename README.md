# Wearable IMU activity classifier

A chest-mounted ESP32 and MPU6050 stream motion data over USB to a Python
pipeline that trains a Random Forest. It has two label sets:

| Task | Labels | Status |
|---|---|---|
| `activity` | sitting, standing, walking, running | 88.9% held out on **simulated data**; not yet tested on real recordings |
| `posture` | good_posture, bad_posture | 4 recordings, 47.8% held out, no better than guessing |

## How it works

1. `sketch_may20a.ino` samples the accelerometer and gyroscope at 50 Hz.
2. `collect_round.py` records each activity to its own labeled CSV.
3. `features.py` cuts recordings into 2 second windows with 50% overlap and
   skips any window that spans a serial dropout. Each window gives 32 time
   domain and tilt features, plus 5 frequency features from the FFT of the
   acceleration magnitude (`spectrum.py`).
4. `train.py` holds out one whole round at a time. Neighboring windows are
   nearly identical, so a random split would leak and inflate the score.
5. `live.py` prints a prediction once per second.

## Results on simulated data

`simulate.py` generates all of the activity data used here. Its step rates,
bounce and noise are hand-picked estimates, not fits to real recordings. The
score shows the pipeline works from end to end. It does not predict accuracy
on a person.

8 simulated rounds, 144,000 rows, 2,848 windows, one round held out at a time:
**88.9%** overall, from 73.9% to 100% depending on the round. Guessing scores
25%.

![Confusion matrix, simulated data](docs/images/confusion_matrix_simulated.png)

To reproduce it, no hardware needed:

    python simulate.py
    python train.py --data data/simulated --out model_activity_simulated.pkl --reports reports/activity_simulated

## Hardware

ESP32 dev board and MPU6050: VCC to 3.3V, GND to GND, SDA to GPIO21, SCL to
GPIO22. Clip it at chest height, facing the same way every time.

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

In the Arduino IDE, install the "Adafruit MPU6050" library and upload
`sketch_may20a.ino`.

## Collect real data

    python collect_round.py --seconds 90

This records all four activities without moving the sensor. Take it off and
clip it back on between rounds. Training needs at least 2 rounds; aim for 5 or
more over different days. The board is tethered by USB, so carry the laptop in
a backpack or use a long cable, and make sure the cable can't trip you.

## Train and run

    python train.py
    python live.py

The model goes to `model_activity.pkl` and the confusion matrix to
`reports/activity/`.

## Posture task

    python collect_pair.py --seconds 90
    python train.py --task posture
    python live.py --model model_posture.pkl

## Tests

    python -m pytest tests -v
