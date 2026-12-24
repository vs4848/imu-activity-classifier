import numpy as np
import pytest

from spectrum import power_spectrum

FS = 50


def _sine(hz, n=100, offset=0.0):
    return offset + np.sin(2 * np.pi * hz * np.arange(n) / FS)


@pytest.mark.parametrize("hz", [1.0, 2.0, 3.0, 10.0])
def test_peak_lands_on_the_sine_frequency(hz):
    freqs, power = power_spectrum(_sine(hz), FS)
    assert np.isclose(freqs[np.argmax(power)], hz)


def test_window_length_does_not_move_the_peak():
    freqs, power = power_spectrum(_sine(2.0, n=200), FS)
    assert np.isclose(freqs[np.argmax(power)], 2.0)


def test_gravity_offset_does_not_hide_the_motion():
    freqs, power = power_spectrum(_sine(2.0, offset=9.81), FS)
    assert np.isclose(freqs[np.argmax(power)], 2.0)
    assert np.isclose(power[0], 0.0, atol=1e-9)


def test_doubling_the_motion_quadruples_the_power():
    _, one = power_spectrum(_sine(2.0), FS)
    _, two = power_spectrum(2 * _sine(2.0), FS)
    assert np.isclose(two.max(), 4 * one.max())
