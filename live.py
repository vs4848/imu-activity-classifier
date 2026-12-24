"""Live prediction from the serial stream.

Usage: python live.py [--model model_activity.pkl] [--port /dev/...]
"""
import argparse
import time
from collections import deque

import joblib
import pandas as pd

from features import MAX_GAP_MS, extract_features
from imu_serial import FIELDS, find_port, open_serial, parse_line

WINDOW = 100          # 2 s at 50 Hz
PREDICT_EVERY_S = 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="model_activity.pkl")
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
            if buf and row["millis"] - buf[-1]["millis"] > MAX_GAP_MS:
                buf.clear()  # dropout: start a fresh window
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
