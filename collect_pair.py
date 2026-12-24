"""Guided paired collection: record good AND bad posture in ONE mounting.

This is the recommended way to collect. The sensor is opened once and you do
NOT unclip it during the run, so every good/bad pair shares the exact same
sensor orientation. That guarantees the only thing differing between your good
and bad data is your actual posture -- which is exactly what the model needs.

Usage:
    python collect_pair.py [--seconds 90] [--rounds 1] [--port /dev/...]

Each segment is saved as its own session file in data/raw/ so train.py can
hold whole sessions out when scoring. Do a few runs across different days
(re-clipping between runs) to build up sessions per class.
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from features import MAX_GAP_MS
from imu_serial import FIELDS, find_port, open_serial, parse_line

GOOD, BAD = "good_posture", "bad_posture"
SAMPLE_HZ = 50


def mean_tilt(rows):
    """Mean pitch and roll (degrees) from a list of sample dicts.

    Same convention as features.py: pitch from -ax, roll from ay/az. Used only
    for the human-readable summary, so good vs bad can be eyeballed.
    """
    ax = np.mean([r["ax"] for r in rows])
    ay = np.mean([r["ay"] for r in rows])
    az = np.mean([r["az"] for r in rows])
    pitch = float(np.degrees(np.arctan2(-ax, np.sqrt(ay ** 2 + az ** 2))))
    roll = float(np.degrees(np.arctan2(ay, az)))
    return pitch, roll


def countdown(label, secs=3):
    for i in range(secs, 0, -1):
        print(f"Get into {label.upper().replace('_', ' ')} in {i}...")
        time.sleep(1)


def record_segment(conn, label, seconds, out_dir, stamp=None):
    """Record one labeled segment to its own CSV. Returns (rows, path)."""
    conn.reset_input_buffer()
    print(f"Recording {seconds}s of {label} -- hold it now.")
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{label}_{stamp}.csv"

    rows = []
    t_end = time.time() + seconds
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        while time.time() < t_end:
            row = parse_line(conn.readline().decode(errors="replace"))
            if row is None:
                continue
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f"  {len(rows)} samples ({t_end - time.time():.0f}s left)")

    expected = seconds * SAMPLE_HZ
    if len(rows) < expected * 0.8:
        print(f"  WARNING: expected ~{expected} samples, got {len(rows)}. "
              "Check the connection.")
    gaps = sum(b["millis"] - a["millis"] > MAX_GAP_MS
               for a, b in zip(rows, rows[1:]))
    if gaps:
        print(f"  WARNING: {gaps} dropouts longer than {MAX_GAP_MS} ms. "
              "Check the cable; windows across them are thrown away.")
    print(f"  Saved {len(rows)} samples to {out_path}")
    return rows, out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=90,
                    help="seconds per posture segment (default 90)")
    ap.add_argument("--rounds", type=int, default=1,
                    help="good+bad pairs to record in this sitting (default 1)")
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    port = args.port or find_port()
    conn = open_serial(port)

    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PAIRED COLLECTION -- clip the sensor ONCE and DO NOT move it")
    print("until this whole run is finished. Same mounting = clean data.")
    print("=" * 60)

    summary = []
    try:
        for r in range(1, args.rounds + 1):
            print(f"\n----- Round {r}/{args.rounds} -----")
            for label in (GOOD, BAD):
                input(f"Press Enter when you're ready to record {label}...")
                countdown(label)
                rows, path = record_segment(conn, label, args.seconds, out_dir)
                pitch, roll = mean_tilt(rows) if rows else (float("nan"),) * 2
                summary.append((label, len(rows), pitch, roll, path.name))
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        conn.close()

    if not summary:
        return

    print("\n" + "=" * 60)
    print("Summary (mean tilt per segment):")
    print(f"{'segment':30s} {'samples':>8s} {'pitch':>8s} {'roll':>8s}")
    for label, n, pitch, roll, name in summary:
        print(f"{name:30s} {n:8d} {pitch:8.1f} {roll:8.1f}")

    # Sanity check: within this mounting, good and bad SHOULD differ in tilt.
    goods = [s for s in summary if s[0] == GOOD]
    bads = [s for s in summary if s[0] == BAD]
    if goods and bads:
        gp = np.mean([s[2] for s in goods])
        bp = np.mean([s[2] for s in bads])
        gr = np.mean([s[3] for s in goods])
        br = np.mean([s[3] for s in bads])
        tilt_gap = ((gp - bp) ** 2 + (gr - br) ** 2) ** 0.5
        print(f"\nGood vs bad mean-tilt gap: {tilt_gap:.1f} deg "
              f"(pitch {gp:.0f}->{bp:.0f}, roll {gr:.0f}->{br:.0f})")
        if tilt_gap < 10:
            print("WARNING: good and bad look almost identical. Make the "
                  "difference more obvious (sit up tall vs. clearly slump) "
                  "and re-record this round.")
        else:
            print("Looks separable. Repeat across a few more sittings "
                  "(re-clip between them), then run: python train.py")


if __name__ == "__main__":
    main()
