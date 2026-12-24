import joblib
import numpy as np
import pandas as pd
import pytest

from features import FEATURE_NAMES
from labels import TASKS
from train import (build_dataset, cross_validate, load_sessions,
                   train_and_evaluate)

ACTIVITY = TASKS["activity"]
# Made-up motion for testing the code: (tilt on ax, bounce size, steps per s)
MOTION = {"sitting": (3.0, 0.0, 0.0), "standing": (0.0, 0.0, 0.0),
          "walking": (0.0, 2.0, 2.0), "running": (0.0, 8.0, 3.0)}


def _write_session(raw, label, round_, n=250):
    rng = np.random.default_rng(round_)
    tilt, bounce, hz = MOTION[label]
    data = {"millis": np.arange(n) * 20}
    for axis in ["ax", "ay", "az", "gx", "gy", "gz"]:
        data[axis] = rng.normal(0, 0.05, n)
    data["ax"] += tilt
    data["az"] += 9.81 + bounce * np.sin(2 * np.pi * hz * np.arange(n) / 50)
    pd.DataFrame(data).to_csv(raw / f"{label}_2026122{round_}-120000.csv",
                              index=False)


def _make_raw_dir(tmp_path, rounds=2):
    raw = tmp_path / "raw"
    raw.mkdir()
    for label in ACTIVITY:
        for r in range(rounds):
            _write_session(raw, label, r)
    return raw


def test_one_round_shares_a_group(tmp_path):
    sessions = load_sessions(_make_raw_dir(tmp_path), ACTIVITY)
    assert len(sessions) == 8
    assert {label for label, _, _ in sessions} == set(ACTIVITY)
    assert {r for _, r, _ in sessions} == {"20261220-120000", "20261221-120000"}


def test_labels_with_underscores_are_parsed(tmp_path):
    (tmp_path / "good_posture_20260620-112502.csv").write_text("millis\n1\n")
    [(label, round_id, _)] = load_sessions(tmp_path, TASKS["posture"])
    assert (label, round_id) == ("good_posture", "20260620-112502")


def test_files_from_another_task_are_ignored(tmp_path):
    raw = _make_raw_dir(tmp_path)
    (raw / "good_posture_20260620-112502.csv").write_text("millis\n1\n")
    assert len(load_sessions(raw, ACTIVITY)) == 8


def test_empty_dir_fails_fast(tmp_path):
    with pytest.raises(SystemExit):
        load_sessions(tmp_path, ACTIVITY)


def test_build_dataset_shapes(tmp_path):
    X, y, groups = build_dataset(load_sessions(_make_raw_dir(tmp_path), ACTIVITY))
    # 250 samples -> 4 windows per session, 8 sessions
    assert X.shape == (32, len(FEATURE_NAMES))
    assert len(y) == len(groups) == 32


def test_no_window_is_scored_by_a_model_that_saw_its_round():
    # The labels flip between rounds, so any leak would score well and a
    # clean split must score zero.
    X = np.array([[0.0], [1.0], [0.0], [1.0]] * 10)
    y = np.array(["a", "b", "b", "a"] * 10)
    groups = np.array(["r1", "r1", "r2", "r2"] * 10)
    assert (cross_validate(X, y, groups) == y).mean() == 0.0


def test_one_round_is_not_enough(tmp_path):
    raw = _make_raw_dir(tmp_path, rounds=1)
    X, y, groups = build_dataset(load_sessions(raw, ACTIVITY))
    with pytest.raises(SystemExit):
        cross_validate(X, y, groups)


def test_missing_activity_fails_fast(tmp_path):
    raw = _make_raw_dir(tmp_path)
    for path in raw.glob("running_*"):
        path.unlink()
    with pytest.raises(SystemExit):
        train_and_evaluate(raw, ACTIVITY, tmp_path / "m.pkl", tmp_path / "r")


def test_end_to_end_on_synthetic_data(tmp_path):
    out, reports = tmp_path / "model.pkl", tmp_path / "reports"
    accuracy = train_and_evaluate(_make_raw_dir(tmp_path, rounds=3), ACTIVITY,
                                  out, reports)
    assert accuracy >= 0.8
    assert (reports / "confusion_matrix.png").exists()
    bundle = joblib.load(out)
    assert bundle["classes"] == ACTIVITY
    assert bundle["feature_names"] == FEATURE_NAMES
