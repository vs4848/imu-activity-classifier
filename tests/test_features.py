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


def test_windows_across_a_dropout_are_skipped():
    df = _df(250)
    df.loc[120:, "millis"] += 5000  # cable drops out between 119 and 120
    starts = [w.index[0] for w in make_windows(df)]
    assert starts == [0, 150]  # 50 and 100 span the gap


def test_exact_window_size_returns_one():
    assert len(make_windows(_df(100), window=100, overlap=0.5)) == 1


from features import extract_features, frequency_features


def _const_window(ax=0.0, ay=0.0, az=9.81, n=100):
    data = {"millis": np.arange(n) * 20}
    for name, val in [("ax", ax), ("ay", ay), ("az", az),
                      ("gx", 0.0), ("gy", 0.0), ("gz", 0.0)]:
        data[name] = np.full(n, val)
    return pd.DataFrame(data)


def test_feature_vector_has_all_time_domain_features():
    feats = extract_features(_const_window())
    # 6 axes * 5 stats + pitch + roll, plus any frequency features
    assert len(feats) - len(frequency_features(_const_window())) == 32


def test_stats_on_constant_window():
    feats = extract_features(_const_window())
    assert np.isclose(feats["az_mean"], 9.81)
    assert np.isclose(feats["az_std"], 0.0, atol=1e-9)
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
