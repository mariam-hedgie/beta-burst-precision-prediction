"""Synthetic signals with known phase, used as ground truth for benchmarks."""

import numpy as np


def synthetic_burst(fs=1000, duration=2.0, freq=20.0, center=1.0, width=0.16,
                    noise_sd=0.0, seed=None):
    """Return a Gaussian-enveloped oscillation and its true phase.

    Parameters
    ----------
    fs : float
        Sampling rate in Hz.
    duration : float
        Signal length in seconds.
    freq : float
        Oscillation frequency in Hz.
    center, width : float
        Time (s) of peak amplitude and envelope standard deviation (s).
    noise_sd : float
        Standard deviation of additive white noise.
    seed : int or None
        Seed for the noise generator.

    Returns
    -------
    time, waveform, envelope, phase : ndarray
        ``phase`` is the generating phase in radians, wrapped to (-pi, pi].
    """
    time = np.arange(int(round(duration * fs))) / fs
    envelope = np.exp(-0.5 * ((time - center) / width) ** 2)
    phase_unwrapped = 2 * np.pi * freq * time
    waveform = envelope * np.cos(phase_unwrapped)
    if noise_sd > 0:
        waveform = waveform + np.random.default_rng(seed).normal(0, noise_sd, time.size)
    phase = np.angle(np.exp(1j * phase_unwrapped))
    return time, waveform, envelope, phase
