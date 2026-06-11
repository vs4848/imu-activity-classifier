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
