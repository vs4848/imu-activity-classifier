"""Frequency content of one window of samples."""
import numpy as np


def power_spectrum(signal, fs):
    """Return (freqs_hz, power) for a 1-D signal sampled at fs Hz.

    Bin k is k * fs / N Hz, so 100 samples at 50 Hz gives 0.5 Hz steps.
    """
    signal = np.asarray(signal, dtype=float)
    # Gravity is a constant 9.81 that would otherwise swamp every other bin.
    centered = signal - signal.mean()
    power = np.abs(np.fft.rfft(centered)) ** 2
    freqs = np.arange(len(power)) * fs / len(signal)
    return freqs, power
