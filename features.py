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
