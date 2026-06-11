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
