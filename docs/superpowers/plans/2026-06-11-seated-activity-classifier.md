# Seated Activity Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Classify seated activities (still_work / slouching / stretching) from a chest-mounted ESP32+MPU6050 streaming over USB serial to a scikit-learn RandomForest on the user's computer.

**Architecture:** Arduino firmware streams 6-axis IMU CSV lines at 50 Hz over serial. Python scripts record labeled sessions, slice them into 2-second windows, extract statistical + tilt features, train a RandomForest with session-held-out evaluation, and run live prediction from the same serial stream.

**Tech Stack:** Arduino (Adafruit MPU6050), Python 3: pyserial, pandas, numpy, scikit-learn, joblib, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-06-11-seated-activity-classifier-design.md` (copied into repo in Task 1).

---

## Environment notes (read first)

- **Project root (Mac path):** `/Users/vishnusentha/Documents/Arduino/sketch_may20a/`
- **Project root (sandbox bash path):** `/sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a/`
  All `bash` commands below use the sandbox path. File tools (Read/Write/Edit) use the Mac path.
- **No serial hardware in the sandbox.** The ESP32 plugs into the user's Mac; the Linux sandbox cannot see it. All `pytest` steps run in the sandbox. Steps marked **[USER-RUN]** (compiling/uploading firmware, `collect.py`, `live.py` with real hardware) must be performed by Vishnu on his Mac — pause and hand off with exact instructions.
- Install Python deps in the sandbox with `pip install -r requirements.txt --break-system-packages`.
- The Arduino sketch file MUST stay named `sketch_may20a.ino` (Arduino requires sketch name = folder name).

## File structure

```
sketch_may20a/
├── sketch_may20a.ino        # firmware: 50 Hz IMU CSV over serial (overwrites old 7-seg code)
├── imu_serial.py            # parse_line, find_port, open_serial (shared by collect/live)
├── features.py              # make_windows, extract_features (pure functions)
├── collect.py               # CLI: record a labeled session to data/raw/
├── train.py                 # CLI: load sessions, train, evaluate, save model.pkl
├── live.py                  # CLI: live prediction from serial
├── tests/
│   ├── test_imu_serial.py
│   ├── test_features.py
│   └── test_train.py
├── data/raw/                # gitignored
├── reports/                 # gitignored
├── requirements.txt
├── README.md
└── docs/superpowers/{specs,plans}/
```

---

### Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`, `.gitignore`, `README.md` (stub)
- Already present: `docs/superpowers/plans/2026-06-11-seated-activity-classifier.md` (this plan), spec file

- [ ] **Step 1: Create requirements.txt**

```
pyserial>=3.5
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
joblib>=1.3
matplotlib>=3.7
pytest>=7.0
```

- [ ] **Step 2: Create .gitignore**

```
data/raw/
reports/
model.pkl
__pycache__/
*.pyc
.pytest_cache/
venv/
```

- [ ] **Step 3: Create README.md stub**

```markdown
# Seated activity classifier

ESP32 + MPU6050 (chest-mounted) → USB serial → scikit-learn RandomForest.
Classifies: still_work, slouching, stretching.

Setup and usage instructions are completed in the final task.
```

- [ ] **Step 4: Copy the spec into the repo**

Copy the approved spec to `docs/superpowers/specs/2026-06-11-seated-activity-classifier-design.md` (content provided by the orchestrator from the session outputs folder).

- [ ] **Step 5: Init git and commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git init
git add .gitignore requirements.txt README.md docs/ sketch_may20a.ino
git commit -m "chore: scaffold seated-activity-classifier project (old 7-seg sketch preserved in history)"
```

Expected: clean commit. Note: committing the OLD sketch first preserves the birthday-display code in git history before Task 2 overwrites it.

- [ ] **Step 6: Install Python deps in sandbox**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
pip install -r requirements.txt --break-system-packages
```

Expected: all packages install (most are preinstalled).

---

### Task 2: Firmware — IMU serial streamer

**Files:**
- Overwrite: `sketch_may20a.ino`

- [ ] **Step 1: Replace sketch contents**

```cpp
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

// Streams: millis,ax,ay,az,gx,gy,gz  at 50 Hz, 115200 baud.
// accel in m/s^2, gyro in rad/s.

Adafruit_MPU6050 mpu;
const unsigned long SAMPLE_INTERVAL_MS = 20;  // 50 Hz
unsigned long lastSample = 0;

void setup() {
  Serial.begin(115200);
  delay(500);

  if (!mpu.begin()) {
    while (true) {
      Serial.println("ERR,MPU6050 not found - check wiring (SDA=21, SCL=22)");
      delay(1000);
    }
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
}

void loop() {
  unsigned long now = millis();
  if (now - lastSample < SAMPLE_INTERVAL_MS) return;
  lastSample = now;

  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  Serial.print(now);
  Serial.print(',');
  Serial.print(a.acceleration.x, 4);
  Serial.print(',');
  Serial.print(a.acceleration.y, 4);
  Serial.print(',');
  Serial.print(a.acceleration.z, 4);
  Serial.print(',');
  Serial.print(g.gyro.x, 4);
  Serial.print(',');
  Serial.print(g.gyro.y, 4);
  Serial.print(',');
  Serial.println(g.gyro.z, 4);
}
```

- [ ] **Step 2 [USER-RUN]: Install library, compile, upload, verify**

Hand off to Vishnu with these instructions:
1. Arduino IDE → Library Manager → install "Adafruit MPU6050" (accept all dependencies: Adafruit Unified Sensor, BusIO).
2. Wire MPU6050: VCC→3.3V, GND→GND, SDA→GPIO21, SCL→GPIO22.
3. Open `sketch_may20a`, select your ESP32 board + port, Upload.
4. Serial Monitor at **115200 baud**: expect ~50 lines/sec like `12345,0.1234,-0.5678,9.8100,0.0012,-0.0034,0.0005`.
5. Tilt the sensor — ax/ay/az values should shift; report back a few sample lines.

Expected: continuous CSV lines; gravity (~9.81) appears on the axis pointing down.

- [ ] **Step 3: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add sketch_may20a.ino
git commit -m "feat: firmware streams 6-axis IMU CSV at 50 Hz over serial"
```

---

### Task 3: imu_serial.parse_line (TDD)

**Files:**
- Create: `imu_serial.py`
- Test: `tests/test_imu_serial.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_imu_serial.py
from imu_serial import parse_line


def test_parse_valid_line():
    row = parse_line("12345,0.1234,-0.5678,9.8100,0.0012,-0.0034,0.0005")
    assert row == {
        "millis": 12345,
        "ax": 0.1234, "ay": -0.5678, "az": 9.81,
        "gx": 0.0012, "gy": -0.0034, "gz": 0.0005,
    }


def test_parse_rejects_wrong_field_count():
    assert parse_line("123,1.0,2.0") is None


def test_parse_rejects_non_numeric():
    assert parse_line("ERR,MPU6050 not found - check wiring") is None


def test_parse_rejects_empty_and_whitespace():
    assert parse_line("") is None
    assert parse_line("   \r\n") is None


def test_parse_strips_whitespace():
    row = parse_line("1,0,0,9.81,0,0,0\r\n")
    assert row is not None
    assert row["millis"] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_imu_serial.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'imu_serial'`

- [ ] **Step 3: Write minimal implementation**

```python
# imu_serial.py
"""Shared serial helpers for the seated activity classifier."""
import sys
import time

FIELDS = ["millis", "ax", "ay", "az", "gx", "gy", "gz"]
BAUD = 115200


def parse_line(line):
    """Parse one firmware CSV line into a dict, or None if malformed."""
    parts = line.strip().split(",")
    if len(parts) != len(FIELDS):
        return None
    try:
        return {
            "millis": int(parts[0]),
            "ax": float(parts[1]),
            "ay": float(parts[2]),
            "az": float(parts[3]),
            "gx": float(parts[4]),
            "gy": float(parts[5]),
            "gz": float(parts[6]),
        }
    except ValueError:
        return None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_imu_serial.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add imu_serial.py tests/test_imu_serial.py
git commit -m "feat: parse_line validates and parses firmware CSV lines"
```

---

### Task 4: features.make_windows (TDD)

**Files:**
- Create: `features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_features.py
import numpy as np
import pandas as pd
from features import make_windows

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def _df(n):
    rng = np.random.default_rng(0)
    data = {"millis": np.arange(n) * 20}
    for axis in AXES:
        data[axis] = rng.normal(size=n)
    return pd.DataFrame(data)


def test_window_count_with_50pct_overlap():
    # 250 samples, window 100, step 50 -> starts at 0,50,100,150 = 4 windows
    windows = make_windows(_df(250), window=100, overlap=0.5)
    assert len(windows) == 4
    assert all(len(w) == 100 for w in windows)


def test_windows_overlap_correctly():
    windows = make_windows(_df(250), window=100, overlap=0.5)
    assert windows[0].index[0] == 0
    assert windows[1].index[0] == 50


def test_input_shorter_than_window_returns_empty():
    assert make_windows(_df(99), window=100, overlap=0.5) == []


def test_exact_window_size_returns_one():
    assert len(make_windows(_df(100), window=100, overlap=0.5)) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_features.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'features'`

- [ ] **Step 3: Write minimal implementation**

```python
# features.py
"""Windowing and feature extraction (pure functions)."""
import numpy as np

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def make_windows(df, window=100, overlap=0.5):
    """Slice a session DataFrame into fixed-size overlapping windows."""
    step = max(1, int(window * (1 - overlap)))
    windows = []
    for start in range(0, len(df) - window + 1, step):
        windows.append(df.iloc[start:start + window])
    return windows
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_features.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add features.py tests/test_features.py
git commit -m "feat: make_windows slices sessions into overlapping windows"
```

---

### Task 5: features.extract_features (TDD)

**Files:**
- Modify: `features.py`
- Test: `tests/test_features.py` (append)

- [ ] **Step 1: Write the failing tests (append to tests/test_features.py)**

```python
from features import extract_features


def _const_window(ax=0.0, ay=0.0, az=9.81, n=100):
    data = {"millis": np.arange(n) * 20}
    for name, val in [("ax", ax), ("ay", ay), ("az", az),
                      ("gx", 0.0), ("gy", 0.0), ("gz", 0.0)]:
        data[name] = np.full(n, val)
    return pd.DataFrame(data)


def test_feature_vector_has_32_features():
    feats = extract_features(_const_window())
    assert len(feats) == 32  # 6 axes * 5 stats + pitch + roll


def test_stats_on_constant_window():
    feats = extract_features(_const_window())
    assert feats["az_mean"] == 9.81
    assert feats["az_std"] == 0.0
    assert feats["az_min"] == 9.81
    assert feats["az_max"] == 9.81
    assert np.isclose(feats["az_rms"], 9.81)


def test_upright_gravity_gives_zero_pitch_roll():
    # Sensor flat: gravity entirely on +Z -> pitch 0, roll 0
    feats = extract_features(_const_window(ax=0.0, ay=0.0, az=9.81))
    assert np.isclose(feats["pitch"], 0.0, atol=1e-6)
    assert np.isclose(feats["roll"], 0.0, atol=1e-6)


def test_forward_tilt_changes_pitch():
    # Gravity shifted onto -X (leaning forward 45 deg)
    g = 9.81 / np.sqrt(2)
    feats = extract_features(_const_window(ax=-g, ay=0.0, az=g))
    assert np.isclose(feats["pitch"], 45.0, atol=0.1)


def test_known_alternating_signal_stats():
    n = 100
    data = {"millis": np.arange(n) * 20}
    for axis in ["ax", "ay", "az", "gx", "gy", "gz"]:
        data[axis] = np.tile([1.0, -1.0], n // 2)
    feats = extract_features(pd.DataFrame(data))
    assert np.isclose(feats["ax_mean"], 0.0)
    assert np.isclose(feats["ax_std"], 1.0)
    assert np.isclose(feats["ax_rms"], 1.0)
```

- [ ] **Step 2: Run tests to verify the new ones fail**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_features.py -v
```

Expected: FAIL — `ImportError: cannot import name 'extract_features'`

- [ ] **Step 3: Implement extract_features (append to features.py)**

```python
def extract_features(window):
    """32 features: per-axis mean/std/min/max/rms + mean pitch & roll (deg).

    Pitch/roll come from the mean accelerometer vector — they capture torso
    tilt, the key signal separating upright from slouched.
    """
    feats = {}
    for axis in AXES:
        v = window[axis].to_numpy()
        feats[f"{axis}_mean"] = float(v.mean())
        feats[f"{axis}_std"] = float(v.std())
        feats[f"{axis}_min"] = float(v.min())
        feats[f"{axis}_max"] = float(v.max())
        feats[f"{axis}_rms"] = float(np.sqrt(np.mean(v ** 2)))

    ax = window["ax"].to_numpy().mean()
    ay = window["ay"].to_numpy().mean()
    az = window["az"].to_numpy().mean()
    feats["pitch"] = float(np.degrees(np.arctan2(-ax, np.sqrt(ay**2 + az**2))))
    feats["roll"] = float(np.degrees(np.arctan2(ay, az)))
    return feats


FEATURE_NAMES = list(extract_features(
    __import__("pandas").DataFrame(
        {k: [0.0, 0.0] for k in ["millis"] + AXES})).keys())
```

Note: `FEATURE_NAMES` gives train.py and live.py a single source of truth for feature ordering.

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_features.py -v
```

Expected: 9 passed (4 windowing + 5 feature tests).

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add features.py tests/test_features.py
git commit -m "feat: extract_features computes 32 stats + tilt features per window"
```

---

### Task 6: Serial port helpers + collect.py

**Files:**
- Modify: `imu_serial.py` (append port helpers)
- Create: `collect.py`

Port helpers touch real hardware, so they are thin and untested; all testable logic (parse_line) is already covered.

- [ ] **Step 1: Append port helpers to imu_serial.py**

```python
def find_port():
    """Best-effort auto-detect of the ESP32 serial port."""
    from serial.tools import list_ports
    hints = ("usbserial", "SLAB", "CP210", "CH340", "wchusb", "ttyUSB", "ttyACM")
    candidates = []
    for p in list_ports.comports():
        text = f"{p.device} {p.description}".lower()
        if any(h.lower() in text for h in hints):
            candidates.append(p.device)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        sys.exit("No ESP32 serial port found. Pass --port explicitly "
                 "(check Arduino IDE > Tools > Port).")
    sys.exit(f"Multiple candidate ports: {candidates}. Pass --port explicitly.")


def open_serial(port, retries=None):
    """Open the port, retrying every 2 s. retries=None means forever."""
    import serial
    attempt = 0
    while True:
        try:
            conn = serial.Serial(port, BAUD, timeout=1)
            conn.reset_input_buffer()
            return conn
        except serial.SerialException as e:
            attempt += 1
            if retries is not None and attempt > retries:
                raise
            print(f"Serial open failed ({e}); retrying in 2 s...")
            time.sleep(2)
```

- [ ] **Step 2: Create collect.py**

```python
# collect.py
"""Record a labeled IMU session to data/raw/<label>_<timestamp>.csv

Usage: python collect.py --label slouching --seconds 90 [--port /dev/...]
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from imu_serial import FIELDS, find_port, open_serial, parse_line

CLASSES = ["still_work", "slouching", "stretching"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, choices=CLASSES)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    port = args.port or find_port()
    conn = open_serial(port)

    for i in (3, 2, 1):
        print(f"Get into position: recording '{args.label}' in {i}...")
        time.sleep(1)
    conn.reset_input_buffer()
    print(f"Recording {args.seconds}s — do the activity now.")

    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{args.label}_{stamp}.csv"

    good, bad = 0, 0
    t_end = time.time() + args.seconds
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        while time.time() < t_end:
            row = parse_line(conn.readline().decode(errors="replace"))
            if row is None:
                bad += 1
                continue
            writer.writerow(row)
            good += 1
            if good % 250 == 0:
                print(f"  {good} samples ({t_end - time.time():.0f}s left)")
    conn.close()

    print(f"Saved {good} samples to {out_path}")
    expected = args.seconds * 50
    if good < expected * 0.8:
        print(f"WARNING: expected ~{expected} samples, got {good}. "
              "Check sample rate / connection.")
    if bad > max(10, good * 0.01):
        print(f"WARNING: {bad} malformed lines skipped (>1%).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify all tests still pass + smoke-check CLI parsing**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/ -v
python3 collect.py --help
python3 -c "import collect" 2>&1 | head -2
```

Expected: 9 passed; help text prints with --label choices; import succeeds.

- [ ] **Step 4 [USER-RUN]: Hardware smoke test**

Hand off to Vishnu (on his Mac, with venv + requirements installed — see README task):
```bash
cd ~/Documents/Arduino/sketch_may20a
python3 collect.py --label still_work --seconds 10
```
Expected: countdown, ~500 samples, file appears in `data/raw/`. Report the printed output back.

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add imu_serial.py collect.py
git commit -m "feat: collect.py records labeled sessions over serial"
```

---

### Task 7: train.py data loading + session split (TDD)

**Files:**
- Create: `train.py`
- Test: `tests/test_train.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_train.py
import numpy as np
import pandas as pd
import pytest
from train import load_sessions, build_dataset, split_by_session

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def _write_session(dir_, label, idx, n=250, az=9.81, noise=0.05, seed=0):
    rng = np.random.default_rng(seed + idx)
    data = {"millis": np.arange(n) * 20}
    for axis in AXES:
        base = az if axis == "az" else 0.0
        data[axis] = base + rng.normal(0, noise, n)
    path = dir_ / f"{label}_2026061{idx}-120000.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _make_raw_dir(tmp_path, sessions_per_class=2):
    raw = tmp_path / "raw"
    raw.mkdir()
    for label, az in [("still_work", 9.81), ("slouching", 5.0), ("stretching", 7.0)]:
        for i in range(sessions_per_class):
            noise = 2.0 if label == "stretching" else 0.05
            _write_session(raw, label, i, az=az, noise=noise)
    return raw


def test_load_sessions_reads_labels_from_filenames(tmp_path):
    raw = _make_raw_dir(tmp_path)
    sessions = load_sessions(raw)
    assert len(sessions) == 6
    labels = sorted({label for label, _, _ in sessions})
    assert labels == ["slouching", "still_work", "stretching"]


def test_load_sessions_ignores_unknown_label_files(tmp_path):
    raw = _make_raw_dir(tmp_path)
    (raw / "junk_20260611-120000.csv").write_text("millis,ax\n1,2\n")
    assert len(load_sessions(raw)) == 6


def test_load_sessions_empty_dir_fails_fast(tmp_path):
    empty = tmp_path / "raw"
    empty.mkdir()
    with pytest.raises(SystemExit):
        load_sessions(empty)


def test_build_dataset_shapes(tmp_path):
    sessions = load_sessions(_make_raw_dir(tmp_path))
    X, y, groups = build_dataset(sessions)
    # 250 samples -> 4 windows per session, 6 sessions -> 24 rows
    assert X.shape == (24, 32)
    assert len(y) == 24
    assert len(groups) == 24


def test_split_by_session_no_leakage(tmp_path):
    sessions = load_sessions(_make_raw_dir(tmp_path))
    X, y, groups = build_dataset(sessions)
    train_idx, test_idx = split_by_session(X, y, groups)
    train_groups = set(groups[i] for i in train_idx)
    test_groups = set(groups[i] for i in test_idx)
    assert train_groups.isdisjoint(test_groups)


def test_split_requires_two_sessions_per_class(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for label in ["still_work", "slouching", "stretching"]:
        _write_session(raw, label, 0)
    sessions = load_sessions(raw)
    X, y, groups = build_dataset(sessions)
    with pytest.raises(SystemExit):
        split_by_session(X, y, groups)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_train.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'train'`

- [ ] **Step 3: Implement loading/splitting in train.py**

```python
# train.py
"""Train the seated activity classifier from data/raw/ sessions.

Usage: python train.py [--data data/raw] [--out model.pkl]
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, extract_features, make_windows

CLASSES = ["still_work", "slouching", "stretching"]


def load_sessions(data_dir):
    """Return list of (label, session_id, DataFrame) from data_dir CSVs."""
    data_dir = Path(data_dir)
    sessions = []
    for path in sorted(data_dir.glob("*.csv")):
        label = path.stem.rsplit("_", 1)[0]
        if label not in CLASSES:
            print(f"Skipping {path.name}: unknown label '{label}'")
            continue
        sessions.append((label, path.stem, pd.read_csv(path)))
    if not sessions:
        sys.exit(f"No labeled CSVs found in {data_dir}. "
                 "Record some with collect.py first.")
    return sessions


def build_dataset(sessions):
    """Windows + features for every session -> X, y, groups arrays."""
    rows, y, groups = [], [], []
    for label, session_id, df in sessions:
        for window in make_windows(df):
            feats = extract_features(window)
            rows.append([feats[name] for name in FEATURE_NAMES])
            y.append(label)
            groups.append(session_id)
    return np.array(rows), np.array(y), np.array(groups)


def split_by_session(X, y, groups, test_size=0.34, seed=42):
    """Split train/test by whole session so windows never leak across."""
    session_labels = {g: label for g, label in zip(groups, y)}
    per_class = Counter(session_labels.values())
    thin = [c for c in CLASSES if per_class.get(c, 0) < 2]
    if thin:
        sys.exit(f"Need >=2 sessions per class to split by session; "
                 f"classes with <2: {thin}. Record more data.")

    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups))
    # Guard: ensure every class appears in train
    if set(y[train_idx]) != set(CLASSES):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + 1)
        train_idx, test_idx = next(gss.split(X, y, groups))
    return train_idx, test_idx
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_train.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add train.py tests/test_train.py
git commit -m "feat: session loading and leakage-free session-level split"
```

---

### Task 8: train.py training + report + model saving (TDD)

**Files:**
- Modify: `train.py` (append)
- Test: `tests/test_train.py` (append)

- [ ] **Step 1: Write the failing test (append to tests/test_train.py)**

```python
from train import train_and_evaluate


def test_end_to_end_on_synthetic_data(tmp_path):
    raw = _make_raw_dir(tmp_path, sessions_per_class=3)
    out = tmp_path / "model.pkl"
    reports = tmp_path / "reports"
    accuracy = train_and_evaluate(raw, out, reports)
    # Synthetic classes are well separated; model should do well
    assert accuracy >= 0.8
    assert out.exists()
    assert (reports / "confusion_matrix.png").exists()

    import joblib
    bundle = joblib.load(out)
    assert set(bundle) == {"model", "feature_names", "classes"}
    assert bundle["feature_names"] == list(__import__("features").FEATURE_NAMES)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/test_train.py::test_end_to_end_on_synthetic_data -v
```

Expected: FAIL — `ImportError: cannot import name 'train_and_evaluate'`

- [ ] **Step 3: Implement training/report/save (append to train.py)**

```python
def train_and_evaluate(data_dir, model_path="model.pkl", reports_dir="reports"):
    """Full pipeline: load -> features -> split -> fit -> report -> save.

    Returns held-out accuracy.
    """
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                                 classification_report)

    sessions = load_sessions(data_dir)
    X, y, groups = build_dataset(sessions)
    print(f"{len(sessions)} sessions -> {len(X)} windows, {X.shape[1]} features")

    train_idx, test_idx = split_by_session(X, y, groups)
    model = RandomForestClassifier(random_state=42)
    model.fit(X[train_idx], y[train_idx])

    y_pred = model.predict(X[test_idx])
    accuracy = accuracy_score(y[test_idx], y_pred)
    print(f"\nHeld-out accuracy (by session): {accuracy:.1%}\n")
    print(classification_report(y[test_idx], y_pred))

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay.from_predictions(
        y[test_idx], y_pred, labels=CLASSES)
    disp.figure_.suptitle("Seated activity — confusion matrix")
    disp.figure_.savefig(reports_dir / "confusion_matrix.png", dpi=150,
                         bbox_inches="tight")
    plt.close(disp.figure_)

    joblib.dump({"model": model, "feature_names": list(FEATURE_NAMES),
                 "classes": CLASSES}, model_path)
    print(f"Saved model to {model_path}; confusion matrix in {reports_dir}/")
    return accuracy


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default="model.pkl")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    train_and_evaluate(args.data, args.out, args.reports)
```

- [ ] **Step 4: Run all tests**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 -m pytest tests/ -v
```

Expected: 21 passed (5 serial + 9 features + 7 train).

- [ ] **Step 5: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add train.py tests/test_train.py
git commit -m "feat: train, evaluate with session-held-out split, save model bundle"
```

---

### Task 9: live.py — real-time prediction

**Files:**
- Create: `live.py`

The rolling-buffer + predict loop is hardware-bound; its building blocks (parse_line, extract_features, the model bundle format) are already unit-tested.

- [ ] **Step 1: Create live.py**

```python
# live.py
"""Live seated-activity prediction from the serial stream.

Usage: python live.py [--model model.pkl] [--port /dev/...]
"""
import argparse
import time
from collections import deque

import joblib
import pandas as pd

from features import extract_features
from imu_serial import FIELDS, find_port, open_serial, parse_line

WINDOW = 100          # 2 s at 50 Hz
PREDICT_EVERY_S = 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="model.pkl")
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, feature_names = bundle["model"], bundle["feature_names"]

    port = args.port or find_port()
    conn = open_serial(port)
    buf = deque(maxlen=WINDOW)
    last_predict = 0.0
    print("Streaming... (Ctrl+C to stop)")

    try:
        while True:
            row = parse_line(conn.readline().decode(errors="replace"))
            if row is None:
                continue
            buf.append(row)
            now = time.time()
            if now - last_predict < PREDICT_EVERY_S:
                continue
            last_predict = now
            if len(buf) < WINDOW:
                print(f"\rbuffering... {len(buf)}/{WINDOW}", end="")
                continue
            feats = extract_features(pd.DataFrame(list(buf), columns=FIELDS))
            X = [[feats[name] for name in feature_names]]
            pred = model.predict(X)[0]
            stamp = time.strftime("%H:%M:%S")
            print(f"\r[{stamp}] {pred:<12}", end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-check imports and CLI**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
python3 live.py --help
python3 -m pytest tests/ -q
```

Expected: help prints; full suite still green.

- [ ] **Step 3 [USER-RUN]: Live sanity check (after first real training in Task 10)**

```bash
cd ~/Documents/Arduino/sketch_may20a
python3 live.py
```
Do each activity for ~30 s; printed class should match. (Requires model.pkl from Task 10.)

- [ ] **Step 4: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add live.py
git commit -m "feat: live.py predicts seated activity once per second"
```

---

### Task 10: README, data collection protocol, first real training run

**Files:**
- Modify: `README.md` (full rewrite)

- [ ] **Step 1: Write the full README**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add README.md
git commit -m "docs: full README with setup, protocol, train and demo usage"
```

- [ ] **Step 3 [USER-RUN]: Collect the real dataset**

Vishnu records ≥5 sessions × 3 classes following the README protocol
(can be spread over days; 2 sessions per class is enough for a first
training run today).

- [ ] **Step 4 [USER-RUN]: First real training run**

```bash
cd ~/Documents/Arduino/sketch_may20a
source venv/bin/activate
python train.py
```
Expected: accuracy printed, `model.pkl` + confusion matrix created.
Report the numbers back. If <85%, the usual fix is more/longer sessions,
not model tuning.

- [ ] **Step 5 [USER-RUN]: Live sanity check**

Run `python live.py`, do each activity ~30 s, confirm predictions match.

- [ ] **Step 6: Final commit**

```bash
cd /sessions/optimistic-clever-davinci/mnt/Arduino/sketch_may20a
git add -A
git commit -m "chore: project complete — first trained model verified live"
```

---

## Self-review notes

- **Spec coverage:** firmware (T2), collector (T6), windowing/features (T4–5),
  session-split training + report + model bundle (T7–8), live demo (T9),
  error handling (parse_line T3, retry/open_serial T6, fail-fast empty dir &
  thin classes T7, buffering message T9), testing (T3–5, T7–8 unit; T8
  synthetic end-to-end; T10 live sanity), data plan + consistency warning
  (T6 warnings, T10 README protocol). Slouch-alert stretch goal: deliberately
  out of MVP, noted in spec.
- **Types consistent:** `parse_line` returns dict keyed by FIELDS; windows are
  DataFrames; `FEATURE_NAMES` is the single ordering authority used by
  build_dataset (T7) and live.py (T9); model bundle keys
  `{model, feature_names, classes}` match between T8 save and T9 load.
- **No placeholders:** every code step contains complete runnable code.

