"""Causal phase estimators.

Each estimator answers: "using only the samples up to and including index i,
what is the phase of the beta rhythm at sample i?" They share one signature,

    estimate(signal, fs, query, **options) -> phase at each index in query

so they can be scored the same way. None of them reads a sample after i.
"""

import numpy as np
from scipy import linalg, signal as sps


def _windows(x, query, width):
    """Rows of x ending at each query index (inclusive), each `width` long."""
    query = np.asarray(query)
    if np.any(query < width - 1):
        raise ValueError("every query index needs a full window of past samples")
    return np.lib.stride_tricks.sliding_window_view(x, width)[query - width + 1]


def sine_fit(x, fs, query, f0=20.0, window=0.2):
    """Fit a fixed-frequency sinusoid to the last `window` seconds.

    Least squares for  x ~ c0 + c1*t + a*cos(w t) + b*sin(w t)  over the
    window (the offset and slope absorb slow drift), then read the fitted
    sinusoid's phase at the window's last sample. Assumes the rhythm keeps
    one frequency and one amplitude across the whole window.
    """
    width = int(round(window * fs))
    t = (np.arange(width) - (width - 1)) / fs          # last sample at t = 0
    w = 2 * np.pi * f0
    design = np.column_stack([np.ones(width), t, np.cos(w * t), np.sin(w * t)])
    coef = np.linalg.lstsq(design, _windows(x, query, width).T, rcond=None)[0]
    a, b = coef[2], coef[3]
    # a*cos(wt) + b*sin(wt) = R*cos(wt - theta), so at t = 0 the phase is -theta
    return -np.arctan2(b, a)


def causal_hilbert(x, fs, query, band=(16.0, 24.0), window=0.5, order=2):
    """Filter causally, then take the Hilbert phase at the newest sample.

    Simple baseline. The causal filter delays the rhythm, and the Hilbert
    transform is least accurate at the edge of its window, which is exactly
    where the answer is read.
    """
    sos = sps.butter(order, band, btype="bandpass", fs=fs, output="sos")
    filtered = sps.sosfilt(sos, x)
    width = int(round(window * fs))
    analytic = sps.hilbert(_windows(filtered, query, width), axis=1)
    return np.angle(analytic[:, -1])


def _yule_walker(seg, order):
    """AR coefficients a1..ap for  x[n] = sum_k a_k x[n-k] + e[n]."""
    seg = seg - seg.mean()
    r = np.correlate(seg, seg, "full")[len(seg) - 1:len(seg) + order] / len(seg)
    return linalg.solve_toeplitz(r[:-1], r[1:])


def ar_hilbert(x, fs, query, band=(16.0, 24.0), window=0.5, edge=0.064,
               ahead=0.064, order=30, downsample=1, filter_order=2):
    """AR forward prediction followed by the Hilbert transform.

    For each query sample (after Zrenner et al., 2018, Brain Stimulation):
      1. take the last `window` seconds and band-pass them with a zero-phase
         filter (fine here: the filter only looks inside the past window);
      2. drop `edge` seconds at each end, where the zero-phase filter is
         distorted by the window boundary;
      3. fit an autoregressive (AR) model to the remaining clean segment;
      4. use it to predict forward across the dropped edge and `ahead`
         seconds beyond the query sample, so "now" is no longer at the edge;
      5. take the Hilbert transform of clean + predicted samples and read
         the phase at the position of the query sample.
    `downsample` lets the AR model see a longer stretch of time with the
    same order (order 30 at 1 kHz spans 30 ms, under one 20 Hz cycle).
    """
    width = int(round(window * fs))
    sos = sps.butter(filter_order, band, btype="bandpass", fs=fs / downsample,
                     output="sos")
    ds = int(downsample)
    out = np.empty(len(query))
    for k, seg in enumerate(_windows(x, query, width)):
        seg = seg[(width - 1) % ds::ds]              # newest sample kept
        rate = fs / ds
        n_edge = int(round(edge * rate))
        n_ahead = int(round(ahead * rate))
        filtered = sps.sosfiltfilt(sos, seg)
        clean = filtered[n_edge:len(filtered) - n_edge]
        coefs = _yule_walker(clean, order)
        # Predict by running the AR recursion with zero input, starting from
        # the last `order` clean samples.
        den = np.concatenate([[1.0], -coefs])
        zi = sps.lfiltic([1.0], den, clean[::-1][:order])
        predicted, _ = sps.lfilter([1.0], den, np.zeros(n_edge + n_ahead), zi=zi)
        extended = np.concatenate([clean, predicted])
        now = len(clean) + n_edge - 1
        out[k] = np.angle(sps.hilbert(extended)[now])
    return out


ESTIMATORS = {
    "Sine fit": sine_fit,
    "Causal Hilbert": causal_hilbert,
    "AR-Hilbert": ar_hilbert,
}
