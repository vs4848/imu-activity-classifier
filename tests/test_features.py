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
