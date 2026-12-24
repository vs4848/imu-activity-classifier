"""Generate SIMULATED activity recordings. Nothing here was measured.

Usage: python simulate.py [--rounds 8] [--seconds 90] [--out data/simulated]

Stands in for collect_round.py so the pipeline can run without hardware. The
motion parameters are hand-picked estimates, not fits to real recordings, so a
score on this data shows that the pipeline works and says nothing about how
well it would do on a person.

Each round draws its own sensor mounting, posture, step rate and bounce, so
holding out a round means predicting a person and mounting not seen before.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import SAMPLE_HZ
from labels import TASKS

G = 9.81
# Steps per second and vertical bounce in m/s^2: (mean, spread between rounds)
GAIT = {"walking": ((1.9, 0.15), (2.5, 0.6)),
        "running": ((2.7, 0.20), (8.0, 1.5))}


def rotation(pitch, roll):
    """Rotation matrix for a pitch then a roll, in radians."""
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    return (np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]))


def drift(rng, n, size):
    """Slow random wander, smoothed over about 2 s, with std near `size`."""
    width = 2 * SAMPLE_HZ
    noise = np.convolve(rng.normal(size=n + width - 1),
                        np.ones(width) / np.sqrt(width), mode="valid")
    return size * noise


def simulate_session(label, rng, mounting, seconds):
    """One recording as a DataFrame with the same columns as a real one."""
    n = seconds * SAMPLE_HZ
    lean = rng.normal(12 if label == "sitting" else 3, 5)  # degrees
    pitch = np.radians(lean + drift(rng, n, 2.0))
    accel = np.stack([-G * np.sin(pitch), drift(rng, n, 0.1),
                      G * np.cos(pitch)], axis=1)
    gyro = np.stack([drift(rng, n, 0.02) for _ in range(3)], axis=1)

    if label in GAIT:
        (rate, rate_sd), (bounce, bounce_sd) = GAIT[label]
        step_hz = rng.normal(rate, rate_sd) + drift(rng, n, 0.05)
        phase = 2 * np.pi * np.cumsum(step_hz) / SAMPLE_HZ
        size = max(0.5, rng.normal(bounce, bounce_sd)) * (1 + drift(rng, n, 0.1))
        accel[:, 2] += size * (np.sin(phase) + 0.3 * np.sin(2 * phase + 0.8))
        accel[:, 0] += 0.4 * size * np.sin(phase + 1.2)
        accel[:, 1] += 0.3 * size * np.sin(phase / 2)  # left-right, per stride
        gyro[:, 2] += 0.1 * size * np.sin(phase / 2)
        gyro[:, 1] += 0.05 * size * np.sin(phase)
    else:
        # Fidgets: a few one-second movements a minute.
        for start in rng.integers(0, n - SAMPLE_HZ, rng.poisson(seconds / 15)):
            bump = np.hanning(SAMPLE_HZ)[:, None]
            accel[start:start + SAMPLE_HZ] += bump * rng.normal(0, 1.5, 3)
            gyro[start:start + SAMPLE_HZ] += bump * rng.normal(0, 0.5, 3)

    accel = accel @ mounting.T + rng.normal(0, 0.05, (n, 3))
    gyro = gyro @ mounting.T + rng.normal(0, 0.005, (n, 3))
    df = pd.DataFrame(np.hstack([accel, gyro]).round(4),
                      columns=["ax", "ay", "az", "gx", "gy", "gz"])
    df.insert(0, "millis", np.arange(n) * 1000 // SAMPLE_HZ)
    return df


def simulate_rounds(out_dir, rounds=8, seconds=90, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = 0
    for r in range(1, rounds + 1):
        mounting = rotation(*np.radians(rng.normal(0, 5, 2)))
        for label in TASKS["activity"]:
            df = simulate_session(label, rng, mounting, seconds)
            df.to_csv(out_dir / f"{label}_simulated-{r:02d}.csv", index=False)
            rows += len(df)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/simulated")
    args = ap.parse_args()
    n = simulate_rounds(args.out, args.rounds, args.seconds, args.seed)
    print(f"Wrote {n} SIMULATED rows to {args.out}")
