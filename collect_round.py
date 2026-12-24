"""Record one round: sitting, standing, walking and running, one mounting.

Usage: python collect_round.py [--seconds 90] [--port /dev/...]

Clip the sensor on once and leave it alone until the round ends. All four
files share one timestamp, so train.py can hold out the whole round. Take the
sensor off and clip it back on before the next round.
"""
import argparse
from datetime import datetime
from pathlib import Path

from collect_pair import countdown, record_segment
from imu_serial import find_port, open_serial
from labels import TASKS


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    conn = open_serial(args.port or find_port())
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    try:
        for label in TASKS["activity"]:
            input(f"\nPress Enter when you're ready to record {label}...")
            countdown(label)
            record_segment(conn, label, args.seconds, out_dir, stamp=stamp)
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
