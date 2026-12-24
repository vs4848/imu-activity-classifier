"""Windowing and feature extraction (pure functions)."""
import numpy as np

from spectrum import power_spectrum

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
SAMPLE_HZ = 50
MAX_GAP_MS = 100  # normal spacing is 20 ms

# Hz. People usually walk near 2 steps per second and run nearer 3.
BANDS = [(0.5, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 10.0)]


def make_windows(df, window=100, overlap=0.5):
    """Slice a session into fixed-size overlapping windows.

    Windows that span a serial dropout are skipped: their samples are not
    evenly spaced, so the statistics and the FFT would both be wrong.
    """
    step = max(1, int(window * (1 - overlap)))
    windows = []
    for start in range(0, len(df) - window + 1, step):
        chunk = df.iloc[start:start + window]
        if chunk["millis"].diff().max() > MAX_GAP_MS:
            continue
        windows.append(chunk)
    return windows


def frequency_features(window):
    """Dominant frequency and band powers of the acceleration magnitude.

    The magnitude ignores which way the sensor is pointing, so these features
    survive the unit being clipped on slightly differently.
    """
    accel = window[["ax", "ay", "az"]].to_numpy()
    freqs, power = power_spectrum(np.linalg.norm(accel, axis=1), SAMPLE_HZ)
    feats = {"dominant_hz": float(freqs[np.argmax(power)])}
    for low, high in BANDS:
        in_band = (freqs >= low) & (freqs < high)
        feats[f"power_{low}_{high}hz"] = float(power[in_band].sum())
    return feats


def extract_features(window):
    """Per-axis mean/std/min/max/rms, mean pitch & roll (deg), frequency.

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
    feats.update(frequency_features(window))
    return feats


FEATURE_NAMES = list(extract_features(
    __import__("pandas").DataFrame(
        {k: [0.0, 0.0] for k in ["millis"] + AXES})).keys())
