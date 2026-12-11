import numpy as np
from scipy import signal as sps

from phase_targeting.estimators import ESTIMATORS
from phase_targeting.metrics import phase_error
from phase_targeting.simulate import simulate


def test_true_phase_matches_hilbert_of_clean_signal():
    sim = simulate(duration=10, seed=3)
    err = phase_error(np.angle(sps.hilbert(sim.clean)), sim.phase)[1000:-1000]
    assert np.max(np.abs(err)) < 0.01


def test_phase_error_wraps():
    assert np.isclose(phase_error(np.pi - 0.1, -np.pi + 0.1), -0.2)


def test_estimators_are_accurate_on_a_clean_sinusoid():
    fs, f0 = 1000.0, 20.0
    t = np.arange(3000) / fs
    x = np.cos(2 * np.pi * f0 * t + 0.3)
    query = np.arange(1000, 3000, 50)
    truth = 2 * np.pi * f0 * t[query] + 0.3
    for name, estimate in ESTIMATORS.items():
        kwargs = {"f0": f0} if name == "Sine fit" else {"band": (16, 24)}
        err = phase_error(estimate(x, fs, query, **kwargs), truth)
        limit = 0.6 if name == "Causal Hilbert" else 0.15   # causal filter delay
        assert np.max(np.abs(err)) < limit, name


def test_estimators_do_not_read_future_samples():
    sim = simulate(duration=3, seed=1)
    query = np.array([1500])
    for name, estimate in ESTIMATORS.items():
        a = estimate(sim.signal, sim.fs, query)
        changed = sim.signal.copy()
        changed[1501:] = 0
        assert np.allclose(a, estimate(changed, sim.fs, query)), name
