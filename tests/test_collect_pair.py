import numpy as np

from collect_pair import mean_tilt


def _rows(ax, ay, az, n=100):
    return [{"ax": ax, "ay": ay, "az": az,
             "gx": 0.0, "gy": 0.0, "gz": 0.0, "millis": i * 20}
            for i in range(n)]


def test_upright_gravity_gives_zero_tilt():
    # Gravity entirely on +Z -> pitch 0, roll 0.
    pitch, roll = mean_tilt(_rows(0.0, 0.0, 9.81))
    assert np.isclose(pitch, 0.0, atol=1e-6)
    assert np.isclose(roll, 0.0, atol=1e-6)


def test_forward_tilt_gives_positive_pitch():
    # Gravity shifted onto -X (leaning forward 45 deg) -> pitch ~ +45.
    g = 9.81 / np.sqrt(2)
    pitch, _ = mean_tilt(_rows(-g, 0.0, g))
    assert np.isclose(pitch, 45.0, atol=0.1)


def test_mean_tilt_averages_over_samples():
    rows = _rows(0.0, 0.0, 9.81, n=10) + _rows(0.0, 0.0, 9.81, n=10)
    pitch, roll = mean_tilt(rows)
    assert np.isclose(pitch, 0.0, atol=1e-6)
    assert np.isclose(roll, 0.0, atol=1e-6)
