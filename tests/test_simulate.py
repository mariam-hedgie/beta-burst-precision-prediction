import numpy as np

from beta_burst import synthetic_burst


def test_shapes_and_peak():
    time, waveform, envelope, phase = synthetic_burst(fs=500, duration=3, center=1.5)
    assert time.shape == waveform.shape == envelope.shape == phase.shape == (1500,)
    assert np.isclose(time[np.argmax(envelope)], 1.5)


def test_phase_matches_waveform():
    _, waveform, envelope, phase = synthetic_burst()
    np.testing.assert_allclose(waveform, envelope * np.cos(phase), atol=1e-12)
