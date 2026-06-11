# Seated Activity Classifier — Design

**Date:** 2026-06-11
**Owner:** Vishnu
**Status:** Approved

## Goal

Classify what Vishnu is doing while seated at a desk, using a chest-mounted
ESP32 + MPU6050 streaming over USB serial to a Python ML pipeline on his
computer. First project in a summer ML roadmap; teaches data collection,
preprocessing, train/test methodology, and evaluation.

## Scope

Three classes:

| Label | Description |
|---|---|
| `still_work` | Upright, minimal motion — typing or reading |
| `slouching` | Slouched or leaning back — sustained posture shift |
| `stretching` | Large occasional movements — stretching, turning, reaching |

Out of scope: standing/walking/running, on-device (TinyML) inference, WiFi
streaming, web dashboard. The Python side reads a generic line stream, so WiFi
can replace serial later without touching the ML code.

## Hardware setup

- ESP32 dev board + MPU6050 (I2C: SDA→21, SCL→22, VCC→3.3V, GND→GND)
- Mounted via chest/shirt clip. **Clip orientation must be consistent**
  between data collection and live use — tilt-angle features depend on it.
- USB cable to computer; serial at 115200 baud.

## Architecture

Four components, each independently testable:

```
[MPU6050] --I2C--> [ESP32 firmware] --serial CSV--> [collect.py] --> data/raw/*.csv
                                                          |
                                                    [train.py] --> model.pkl + report
                                                          |
                                       [live.py] <-- serial CSV (same firmware)
```

### 1. Firmware — `firmware/imu_stream/imu_stream.ino`

- Arduino sketch using the Adafruit MPU6050 library.
- Samples accelerometer + gyro at 50 Hz.
- Prints one CSV line per sample: `millis,ax,ay,az,gx,gy,gz`
  (accel in m/s², gyro in rad/s).
- No buttons, no logic, no config. A dumb sensor pipe that never changes.

### 2. Data collector — `collect.py`

- CLI: `python collect.py --label slouching --seconds 90 [--port AUTO]`
- Validates `--label` against the three class names.
- Reads serial, skips malformed lines (count them, warn at end if >1%),
  auto-detects the serial port when possible.
- Writes `data/raw/<label>_<YYYYMMDD-HHMMSS>.csv` with a header row.
- Prints a 3-second countdown before recording so setup motion isn't captured.

**Data plan:** ≥5 sessions × 1–2 min per class, collected across at least two
different days/sittings. ~15+ files total before first training run.

### 3. Training pipeline — `train.py` + `features.py`

- `features.py` (pure functions, unit-tested):
  - `make_windows(df, window=100, overlap=0.5)` → list of 100-sample windows
    (2 s at 50 Hz, 50% overlap).
  - `extract_features(window)` → per-axis mean, std, min, max, RMS (6 axes ×
    5 stats = 30 features) + mean pitch and roll from accelerometer
    (32 features total). Pitch/roll capture torso tilt — the key signal for
    slouch vs upright.
- `train.py`:
  - Loads every CSV in `data/raw/`, derives the label from the filename.
  - **Splits train/test by session file**, never by window — windows within a
    session are near-duplicates and a random split would inflate accuracy.
  - Trains `RandomForestClassifier` (default params, `random_state` fixed).
  - Reports: held-out accuracy, per-class precision/recall, confusion matrix
    (printed + saved as `reports/confusion_matrix.png`).
  - Saves `model.pkl` (model + feature names + class list via joblib).

### 4. Live demo — `live.py`

- Loads `model.pkl`, opens serial, keeps a rolling 100-sample buffer.
- Once per second: extract features from the current buffer, predict, print
  the class with a timestamp (single updating line).
- Stretch goal (post-MVP): alert after N continuous minutes of `slouching`.

## Error handling

- Malformed/partial serial lines: skip silently, count, warn if >1%.
- Serial disconnect: retry connection every 2 s with a clear message.
- `train.py` fails fast with a readable error if a class has <2 sessions
  (can't split by session) or `data/raw/` is empty.
- `live.py` shows "buffering…" until the first full window exists.

## Testing

- Unit tests (pytest): windowing (count, size, overlap math, short-input
  edge case) and feature extraction (known synthetic input → known stats;
  flat gravity-only window → expected pitch/roll).
- Model evaluation: session-held-out accuracy + confusion matrix. Success
  bar: ≥85% held-out accuracy; confusion mainly between `still_work` and
  `slouching` is expected and acceptable at first.
- Live sanity check: perform each activity for 30 s, confirm the printed
  class matches.

## Stack

Arduino IDE (Adafruit MPU6050 + dependencies); Python 3 with pyserial,
pandas, numpy, scikit-learn, joblib, matplotlib, pytest.

## Repo layout

```
seated-activity-classifier/
├── firmware/imu_stream/imu_stream.ino
├── collect.py
├── features.py
├── train.py
├── live.py
├── tests/test_features.py
├── data/raw/          (gitignored)
├── reports/           (gitignored)
├── requirements.txt
└── README.md
```
