# Seated activity classifier

Chest-mounted ESP32 + MPU6050 → USB serial → RandomForest.
Classifies: `still_work`, `slouching`, `stretching`.

## Hardware

- ESP32 dev board + MPU6050: VCC→3.3V, GND→GND, SDA→GPIO21, SCL→GPIO22
- Clip the unit to your shirt at chest height. **Keep the same orientation
  every time** — tilt features depend on it.

## Mac setup (one-time)

    cd ~/Documents/Arduino/sketch_may20a
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Firmware: open this folder in Arduino IDE, install the "Adafruit MPU6050"
library (+ dependencies), upload `sketch_may20a.ino` (115200 baud).

## Collect data

    source venv/bin/activate
    python collect.py --label still_work --seconds 90
    python collect.py --label slouching  --seconds 90
    python collect.py --label stretching --seconds 90

Protocol: at least 5 sessions per class, 60–90 s each, spread over 2+
different days/sittings. Re-clip the sensor between sessions so the model
sees natural placement variation.

## Train

    python train.py

Prints session-held-out accuracy + per-class report; saves `model.pkl` and
`reports/confusion_matrix.png`. Success bar: ≥85% accuracy. If accuracy is
low, collect more sessions before tuning anything.

## Live demo

    python live.py

Prints the predicted activity once per second. Ctrl+C to stop.

## Tests

    python -m pytest tests/ -v
