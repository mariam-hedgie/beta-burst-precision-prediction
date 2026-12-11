"""Circular error between an estimated phase and the true phase."""

import numpy as np

from .simulate import SEGMENTS


def phase_error(estimate, truth):
    """Signed error in radians, wrapped to (-pi, pi]. Positive = estimate leads."""
    return np.angle(np.exp(1j * (np.asarray(estimate) - np.asarray(truth))))


def summarize(error):
    """Summary of a set of signed errors (radians)."""
    error = np.asarray(error)
    resultant = np.mean(np.exp(1j * error))
    return {
        "n": error.size,
        "mean_abs_deg": np.degrees(np.mean(np.abs(error))),
        "bias_deg": np.degrees(np.angle(resultant)),
        # 1 = every estimate off by the same amount; 0 = errors spread evenly
        "consistency": np.abs(resultant),
        "within_45_deg": np.mean(np.abs(error) <= np.pi / 4),
    }


def by_segment(error, segment):
    """summarize() for each burst segment."""
    return {name: summarize(error[segment == i]) for i, name in enumerate(SEGMENTS)
            if np.any(segment == i)}
