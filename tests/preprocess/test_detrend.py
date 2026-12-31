"""Detrend preprocessor tests (CHUNK-3), including ``get_baseline`` (BUG-08)."""

import numpy as np
import pytest

from clampsuite.preprocess.detrend import (
    ExpDecay,
    LSQSpline,
    Mean,
    Median,
    Polynomial,
)
from clampsuite.preprocess.filter import NoFilter as NoFilterFilter

FS = 1000.0


def constant_plus_sine(n: int = 1000, offset: float = 5.0) -> np.ndarray:
    t = np.arange(n) / FS
    return offset + np.sin(2 * np.pi * 5 * t)


def test_mean_detrend():
    data = constant_plus_sine()
    proc = Mean()
    result = proc(data, FS)
    assert result.shape == data.shape
    assert np.allclose(result, np.sin(2 * np.pi * 5 * np.arange(1000) / FS))
    assert proc.baseline_ is not None
    assert np.allclose(proc.baseline_, 5.0)


def test_mean_window():
    data = np.concatenate([np.full(200, 5.0), np.linspace(5.0, 10.0, 800)])
    proc = Mean(start=0, end=100)  # ms -> first 100 samples at fs = 1000
    result = proc(data, FS)
    assert proc.baseline_ is not None
    assert np.allclose(proc.baseline_, 5.0)
    assert np.allclose(result[:200], 0.0)


def test_median_detrend():
    data = constant_plus_sine()
    proc = Median()
    result = proc(data, FS)
    assert np.allclose(result, data - 5.0, atol=1e-6)
    assert proc.baseline_ is not None
    assert np.allclose(proc.baseline_, 5.0)


@pytest.mark.parametrize("fs", [100.0, 500.0, 10000.0])
@pytest.mark.parametrize("step, func", [(Mean, np.mean), (Median, np.median)])
def test_default_end_is_the_end_of_the_trace(step, func, fs):
    # BUG-73: below 1000 Hz the last part of the trace was left out.
    data = np.arange(1000.0) ** 2
    proc = step(start=50)
    proc(data, fs)
    assert np.allclose(proc.baseline_, func(data[int(0.05 * fs) :]))


def test_exp_decay_single():
    fs = 1000.0
    n = 2000
    peak = 500
    amp, tau = 10.0, 0.2
    t = np.arange(n) / fs
    data = np.zeros(n)
    data[peak:] = amp * np.exp(-(t[peak:] - t[peak]) / tau)
    proc = ExpDecay(n_decays=1)
    result = proc(data, fs)
    assert result.shape == data.shape
    assert proc.baseline_ is not None
    assert np.allclose(proc.baseline_[:peak], 0.0)
    assert np.allclose(result[peak:], 0.0, atol=0.1)


def test_exp_decay_double():
    fs = 1000.0
    n = 4000
    peak = 200
    t = np.arange(n) / fs
    data = np.zeros(n)
    data[peak:] = 5.0 * np.exp(-(t[peak:] - t[peak]) / 0.05) + 5.0 * np.exp(
        -(t[peak:] - t[peak]) / 0.5
    )
    proc = ExpDecay(n_decays=2)
    result = proc(data, fs)
    assert result.shape == data.shape
    assert np.allclose(result[peak : peak + 500], 0.0, atol=0.5)


def test_polynomial_detrend():
    n = 500
    i = np.arange(n, dtype=float)
    data = 3.0 + 2.0 * i + i**2
    proc = Polynomial(degree=2)
    result = proc(data, FS)
    assert np.allclose(result, 0.0, atol=1e-6)
    assert proc.baseline_ is not None
    assert np.allclose(proc.baseline_, data)


def test_lsq_spline_detrend():
    t = np.arange(1000) / FS
    data = np.sin(2 * np.pi * 5 * t)
    proc = LSQSpline(degree=3, n_knots=20)
    result = proc(data, FS)
    assert result.shape == data.shape
    assert np.std(result) < 0.3


# ------------------------------------------------- get_baseline (BUG-08) --
def test_get_baseline_mean_detrend(make_acq):
    acq = make_acq(array=np.full(10000, 5.0))
    acq.add_preprocessor(Mean())
    baseline = acq.get_baseline()
    assert np.allclose(baseline, 5.0)


def test_get_baseline_gain_applied(make_acq):
    acq = make_acq(array=np.full(10000, 5.0), gain=2.0)
    acq.add_preprocessor(Mean())
    assert np.allclose(acq.get_baseline(), 10.0)


def test_get_baseline_no_detrend_returns_data(make_acq):
    acq = make_acq(array=np.arange(10000.0))
    acq.add_preprocessor(NoFilterFilter())
    baseline = acq.get_baseline()
    assert np.array_equal(baseline, np.arange(10000.0))


def test_get_baseline_no_preprocessors_returns_data(make_acq):
    acq = make_acq(array=np.arange(10000.0))
    assert np.array_equal(acq.get_baseline(), np.arange(10000.0))


def test_get_baseline_step_limits_preprocessors(make_acq):
    data = constant_plus_sine(10000)
    acq = make_acq(array=data)
    acq.add_preprocessor([NoFilterFilter(), Mean()])
    assert np.array_equal(acq.get_baseline(step=1), data)
    assert np.allclose(acq.get_baseline(step=2), 5.0)
    assert np.allclose(acq.get_baseline(), 5.0)
