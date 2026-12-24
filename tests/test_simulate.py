import numpy as np
import pytest

from features import AXES, extract_features, make_windows
from simulate import rotation, simulate_rounds, simulate_session


def _session(label):
    return simulate_session(label, np.random.default_rng(1), np.eye(3), 20)


def test_same_columns_and_rate_as_a_real_recording():
    df = _session("walking")
    assert list(df.columns) == ["millis"] + AXES
    assert (df["millis"].diff().dropna() == 20).all()
    assert len(df) == 1000


@pytest.mark.parametrize("label,low,high", [("walking", 1.4, 2.4),
                                            ("running", 2.2, 3.4)])
def test_dominant_frequency_is_the_step_rate(label, low, high):
    peaks = [extract_features(w)["dominant_hz"]
             for w in make_windows(_session(label))]
    assert low <= np.median(peaks) <= high


def test_mounting_preserves_gravity():
    r = rotation(0.3, -0.2)
    assert np.allclose(r @ r.T, np.eye(3))


def test_files_are_named_as_simulated_and_repeatable(tmp_path):
    simulate_rounds(tmp_path / "a", rounds=2, seconds=5, seed=3)
    simulate_rounds(tmp_path / "b", rounds=2, seconds=5, seed=3)
    files = sorted((tmp_path / "a").iterdir())
    assert len(files) == 8
    assert all("simulated" in f.name for f in files)
    assert all(f.read_text() == (tmp_path / "b" / f.name).read_text()
               for f in files)
