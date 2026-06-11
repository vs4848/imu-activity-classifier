import numpy as np
import pandas as pd
import pytest
from train import load_sessions, build_dataset, split_by_session

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def _write_session(dir_, label, idx, n=250, az=9.81, noise=0.05, seed=0):
    rng = np.random.default_rng(seed + idx)
    data = {"millis": np.arange(n) * 20}
    for axis in AXES:
        base = az if axis == "az" else 0.0
        data[axis] = base + rng.normal(0, noise, n)
    path = dir_ / f"{label}_2026061{idx}-120000.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _make_raw_dir(tmp_path, sessions_per_class=2):
    raw = tmp_path / "raw"
    raw.mkdir()
    for label, az in [("still_work", 9.81), ("slouching", 5.0), ("stretching", 7.0)]:
        for i in range(sessions_per_class):
            noise = 2.0 if label == "stretching" else 0.05
            _write_session(raw, label, i, az=az, noise=noise)
    return raw


def test_load_sessions_reads_labels_from_filenames(tmp_path):
    raw = _make_raw_dir(tmp_path)
    sessions = load_sessions(raw)
    assert len(sessions) == 6
    labels = sorted({label for label, _, _ in sessions})
    assert labels == ["slouching", "still_work", "stretching"]


def test_load_sessions_ignores_unknown_label_files(tmp_path):
    raw = _make_raw_dir(tmp_path)
    (raw / "junk_20260611-120000.csv").write_text("millis,ax\n1,2\n")
    assert len(load_sessions(raw)) == 6


def test_load_sessions_empty_dir_fails_fast(tmp_path):
    empty = tmp_path / "raw"
    empty.mkdir()
    with pytest.raises(SystemExit):
        load_sessions(empty)


def test_build_dataset_shapes(tmp_path):
    sessions = load_sessions(_make_raw_dir(tmp_path))
    X, y, groups = build_dataset(sessions)
    # 250 samples -> 4 windows per session, 6 sessions -> 24 rows
    assert X.shape == (24, 32)
    assert len(y) == 24
    assert len(groups) == 24


def test_split_by_session_no_leakage(tmp_path):
    sessions = load_sessions(_make_raw_dir(tmp_path))
    X, y, groups = build_dataset(sessions)
    train_idx, test_idx = split_by_session(X, y, groups)
    train_groups = set(groups[i] for i in train_idx)
    test_groups = set(groups[i] for i in test_idx)
    assert train_groups.isdisjoint(test_groups)


def test_split_requires_two_sessions_per_class(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for label in ["still_work", "slouching", "stretching"]:
        _write_session(raw, label, 0)
    sessions = load_sessions(raw)
    X, y, groups = build_dataset(sessions)
    with pytest.raises(SystemExit):
        split_by_session(X, y, groups)


from train import train_and_evaluate


def test_end_to_end_on_synthetic_data(tmp_path):
    raw = _make_raw_dir(tmp_path, sessions_per_class=3)
    out = tmp_path / "model.pkl"
    reports = tmp_path / "reports"
    accuracy = train_and_evaluate(raw, out, reports)
    # Synthetic classes are well separated; model should do well
    assert accuracy >= 0.8
    assert out.exists()
    assert (reports / "confusion_matrix.png").exists()

    import joblib
    bundle = joblib.load(out)
    assert set(bundle) == {"model", "feature_names", "classes"}
    assert bundle["feature_names"] == list(__import__("features").FEATURE_NAMES)
