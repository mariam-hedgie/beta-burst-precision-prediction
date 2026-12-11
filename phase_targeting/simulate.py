"""Simulate beta bursts whose phase is known at every sample.

The signal is one oscillator whose amplitude rises and falls:

    x(t) = a(t) * cos(phi(t)) + noise(t)

phi(t) is built by integrating a slowly drifting frequency, so the true
phase is known exactly. a(t) is a small ongoing amplitude plus a series of
smooth bursts. The noise is 1/f ("pink"), which resembles the background
of field potentials more than white noise does.
"""

from dataclasses import dataclass

import numpy as np

SEGMENTS = ("between", "onset", "peak", "decay")


@dataclass
class Simulation:
    fs: float
    time: np.ndarray
    signal: np.ndarray        # what an estimator sees
    clean: np.ndarray         # a(t) * cos(phi(t)), no noise
    phase: np.ndarray         # true phase, wrapped to (-pi, pi]
    envelope: np.ndarray      # a(t)
    frequency: np.ndarray     # instantaneous frequency in Hz
    segment: np.ndarray       # index into SEGMENTS for each sample
    burst_peaks: np.ndarray   # sample index of each burst's peak
    burst_durations: np.ndarray  # seconds above half of the burst's height


def pink_noise(n, rng):
    """Noise with power falling as 1/f, scaled to unit standard deviation."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    noise = np.fft.irfft(spectrum / np.sqrt(freqs), n)
    return noise / noise.std()


def simulate(duration=60.0, fs=1000.0, f0=20.0, freq_drift=1.5,
             baseline_amp=0.15, burst_rate=1.0, burst_amp=(0.6, 1.4),
             burst_duration=(0.1, 0.6), snr_db=0.0, seed=0,
             peak_fraction=0.75, edge_fraction=0.1):
    """Return a Simulation.

    duration, fs      length in seconds and sampling rate in Hz
    f0, freq_drift    centre frequency and the SD (Hz) of its slow drift
    baseline_amp      amplitude of the ongoing rhythm between bursts
    burst_rate        mean bursts per second (they may overlap)
    burst_amp         range of burst heights, added to the baseline
    burst_duration    range of burst widths (full width at half height), s
    snr_db            power of the clean signal over power of the noise
    peak_fraction     a sample counts as "peak" when the burst part of the
                      envelope is at least this fraction of that burst's height
    edge_fraction     a burst starts and ends where it falls below this
                      fraction of its height; outside every burst is "between"
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    time = np.arange(n) / fs

    # Frequency: smooth random wander around f0 (low-pass filtered noise).
    wander = np.cumsum(rng.standard_normal(n))
    kernel = np.hanning(int(fs))  # ~1 s smoothing
    wander = np.convolve(wander - wander.mean(), kernel / kernel.sum(), "same")
    wander = (wander - wander.mean()) / (wander.std() + 1e-12)
    frequency = f0 + freq_drift * wander
    unwrapped = 2 * np.pi * np.cumsum(frequency) / fs + rng.uniform(0, 2 * np.pi)

    # Bursts: Gaussian bumps at random times, kept away from the edges.
    n_bursts = rng.poisson(burst_rate * duration)
    centres = np.sort(rng.uniform(0.5, duration - 0.5, n_bursts))
    heights = rng.uniform(*burst_amp, n_bursts)
    fwhm = rng.uniform(*burst_duration, n_bursts)
    sigmas = fwhm / (2 * np.sqrt(2 * np.log(2)))
    bumps = heights[:, None] * np.exp(-0.5 * ((time[None, :] - centres[:, None]) / sigmas[:, None]) ** 2)
    envelope = baseline_amp + bumps.sum(axis=0)

    # Label each sample by the burst that dominates it there.
    segment = np.zeros(n, dtype=int)
    if n_bursts:
        owner = bumps.argmax(axis=0)
        relative = bumps[owner, np.arange(n)] / heights[owner]
        after_peak = time > centres[owner]
        inside = relative >= edge_fraction
        segment[inside & ~after_peak] = SEGMENTS.index("onset")
        segment[inside & after_peak] = SEGMENTS.index("decay")
        segment[relative >= peak_fraction] = SEGMENTS.index("peak")

    clean = envelope * np.cos(unwrapped)
    signal_power = np.mean(clean ** 2)
    noise = pink_noise(n, rng) * np.sqrt(signal_power / 10 ** (snr_db / 10))

    return Simulation(
        fs=fs, time=time, signal=clean + noise, clean=clean,
        phase=np.angle(np.exp(1j * unwrapped)), envelope=envelope,
        frequency=frequency, segment=segment,
        burst_peaks=np.round(centres * fs).astype(int), burst_durations=fwhm,
    )
