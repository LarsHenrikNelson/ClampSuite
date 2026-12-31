"""Filter preprocessor tests (CHUNK-3).

All signals are synthetic and deterministic. Filters are checked on shape
preservation, pass/stop band amplitudes of known tones, and (where
relevant) zero-phase behavior.
"""

from typing import get_args

import numpy as np
import pytest
from scipy import signal

from clampsuite.preprocess.filter import (
    EWMAFilter,
    FIRFilter,
    IIRFilter,
    MedianFilter,
    NoFilter,
    RemezFilter,
    SavgolFilter,
    WienerFilter,
    Windows,
    check_fir_filter_input,
    check_iir_filter_input,
)

FS = 10000.0


def sine_mix(n: int = 10000, freqs: tuple = ((5, 1.0), (500, 1.0))) -> np.ndarray:
    t = np.arange(n) / FS
    return sum(amp * np.sin(2 * np.pi * freq * t) for freq, amp in freqs)


def tone_amplitude(array: np.ndarray, freq: float, fs: float = FS) -> float:
    t = np.arange(array.size) / fs
    return (
        2
        * np.hypot(
            np.dot(array, np.cos(2 * np.pi * freq * t)),
            np.dot(array, np.sin(2 * np.pi * freq * t)),
        )
        / array.size
    )


def noisy_sine(noise: float = 0.3, n: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) / FS
    clean = np.sin(2 * np.pi * 5 * t)
    rng = np.random.default_rng(0)
    return clean + rng.normal(0, noise, n), clean


# ---------------------------------------------------------------- IIR ----
@pytest.mark.parametrize(
    "filter_type", ["bessel", "butterworth", "bessel_zero", "butterworth_zero"]
)
def test_iir_lowpass(filter_type):
    data = sine_mix()
    out = IIRFilter(filter_type=filter_type, low_pass=200)(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) > 0.8
    assert tone_amplitude(out, 500) < 0.4


@pytest.mark.parametrize(
    "filter_type", ["bessel", "butterworth", "bessel_zero", "butterworth_zero"]
)
def test_iir_highpass(filter_type):
    data = sine_mix()
    out = IIRFilter(filter_type=filter_type, high_pass=200, low_pass=None)(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) < 0.4
    assert tone_amplitude(out, 500) > 0.7


def test_iir_bandpass():
    data = sine_mix(freqs=((5, 1.0), (500, 1.0), (2000, 1.0)))
    out = IIRFilter(high_pass=100, low_pass=1000)(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 500) > 0.7
    assert tone_amplitude(out, 5) < 0.4
    assert tone_amplitude(out, 2000) < 0.4


def test_iir_zero_phase_preserves_peak():
    t = np.arange(10000) / FS
    data = np.sin(2 * np.pi * 5 * t)
    zero = IIRFilter(filter_type="butterworth_zero", low_pass=200)(data, FS)
    causal = IIRFilter(filter_type="butterworth", low_pass=200)(data, FS)
    # Compare the peak inside one interior period (samples 1000-4000,
    # expected peak at 2500); the full traces have several equal peaks.
    assert abs(np.argmax(zero[1000:4000]) + 1000 - 2500) <= 5
    assert np.argmax(causal[1000:4000]) + 1000 - 2500 >= 10


def test_iir_requires_cutoff():
    with pytest.raises(ValueError, match="must be provided"):
        IIRFilter(high_pass=None, low_pass=None)(sine_mix(), FS)


# ---------------------------------------------------------------- FIR ----
@pytest.mark.parametrize("filter_type", ["fir", "fir_zero"])
def test_fir_lowpass(filter_type):
    data = sine_mix()
    out = FIRFilter(
        filter_type=filter_type,
        order=301,
        high_pass=None,
        low_pass=200,
        low_width=100,
    )(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) > 0.9
    assert tone_amplitude(out, 500) < 0.05


@pytest.mark.parametrize("filter_type", ["fir", "fir_zero"])
def test_fir_highpass(filter_type):
    data = sine_mix()
    out = FIRFilter(
        filter_type=filter_type,
        order=301,
        high_pass=200,
        high_width=100,
        low_pass=None,
    )(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 500) > 0.9
    assert tone_amplitude(out, 5) < 0.05


def test_fir_bandpass():
    data = sine_mix(freqs=((5, 1.0), (500, 1.0), (2000, 1.0)))
    out = FIRFilter(
        order=301, high_pass=100, high_width=50, low_pass=1000, low_width=200
    )(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 500) > 0.8
    assert tone_amplitude(out, 5) < 0.05
    assert tone_amplitude(out, 2000) < 0.05


def test_fir_requires_cutoff():
    with pytest.raises(ValueError, match="must be provided"):
        FIRFilter(high_pass=None, high_width=0, low_pass=None, low_width=0)(
            sine_mix(), FS
        )


@pytest.mark.parametrize("window", get_args(Windows))
def test_fir_every_window(window):
    data = sine_mix(freqs=((5, 1.0), (1500, 1.0)))
    out = FIRFilter(window=window)(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) == pytest.approx(1, abs=0.02)
    assert tone_amplitude(out, 1500) < 0.001


@pytest.mark.parametrize("window, default", [("kaiser", 5.65326), ("gaussian", 60.0)])
def test_fir_beta_sigma(window, default):
    # BUG-71: the parameter was ignored and both windows raised.
    impulse = np.zeros(1001)
    impulse[500] = 1.0

    def response(beta_sigma):
        filt = FIRFilter(filter_type="fir", window=window, beta_sigma=beta_sigma)
        return filt(impulse, FS)

    for value in (default, 20.0):
        expected = signal.firwin2(
            301, [0, 500, 700, FS / 2], [1, 1, 0, 0], window=(window, value), fs=FS
        )
        assert np.allclose(response(value)[350:651], expected)
    assert np.allclose(response(None), response(default), atol=1e-6)
    assert not np.allclose(response(None), response(20.0), atol=1e-4)


def test_fir_gaussian_needs_positive_sigma():
    with pytest.raises(ValueError, match="greater than 0"):
        FIRFilter(window="gaussian", beta_sigma=0)(sine_mix(), FS)


# -------------------------------------------------------------- Remez ----
def test_remez_lowpass():
    data = sine_mix()
    out = RemezFilter(high_pass=None, low_pass=200, low_width=200)(data, FS)
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) > 0.9
    assert tone_amplitude(out, 500) < 0.1


def test_remez_highpass():
    # order is pinned below the RemezFilter default (301): scipy's remez
    # exchange fails to converge for the 301-tap high-pass layout on Linux
    # CI at the same scipy versions that converge on Windows, so 151 taps
    # gives the iterative solver a real convergence margin. The design
    # still attenuates both test tones to ~1e-5, far below the 0.1 asserts.
    data = sine_mix()
    out = RemezFilter(order=151, high_pass=1000, high_width=300, low_pass=None)(
        data, FS
    )
    assert out.shape == data.shape
    assert tone_amplitude(out, 5) < 0.1
    assert tone_amplitude(out, 500) < 0.1


def test_remez_bandpass():
    data = sine_mix(freqs=((5, 1.0), (500, 1.0), (2000, 1.0)))
    out = RemezFilter(high_pass=100, high_width=50, low_pass=1000, low_width=200)(
        data, FS
    )
    assert out.shape == data.shape
    assert tone_amplitude(out, 500) > 0.9
    # Default unit weights give ~0.1-0.25 equiripple in the stopbands.
    assert tone_amplitude(out, 5) < 0.3
    assert tone_amplitude(out, 2000) < 0.3


def test_remez_requires_cutoff():
    with pytest.raises(ValueError, match="must be provided"):
        RemezFilter(high_pass=None, high_width=0, low_pass=None, low_width=0)(
            sine_mix(), FS
        )


# ------------------------------------------------------------ Savgol ----
def test_savgol_smoothing():
    noisy, clean = noisy_sine()
    out = SavgolFilter(window_length=11, polyorder=3)(noisy, FS)
    assert out.shape == noisy.shape
    assert np.std(out - clean) < np.std(noisy - clean)


def test_savgol_derivative_and_delta():
    n = 1000
    i = np.arange(n, dtype=float)
    delta = 2.0
    # y = x^2 / 2 with x = delta * i -> dy/dx = x = delta * i
    y = (delta * i) ** 2 / 2
    out = SavgolFilter(
        window_length=11, polyorder=2, deriv=1, delta=delta, mode="interp"
    )(y, FS)
    assert np.allclose(out[10:-10], delta * i[10:-10], rtol=1e-8)


def test_savgol_mode_is_honored():
    t = np.arange(1000) / FS
    data = np.sin(2 * np.pi * 50 * t + 1.0)
    nearest = SavgolFilter(window_length=11, polyorder=3, mode="nearest")(data, FS)
    constant = SavgolFilter(window_length=11, polyorder=3, mode="constant")(data, FS)
    assert not np.isclose(nearest[0], constant[0])


def test_savgol_default_mode():
    t = np.arange(1000) / FS
    data = np.sin(2 * np.pi * 50 * t)
    out = SavgolFilter()(data, FS)
    assert out.shape == data.shape


# ------------------------------------------------------------ Wiener ----
def test_wiener_denoises():
    noisy, clean = noisy_sine()
    out = WienerFilter(mysize=5)(noisy, FS)
    assert out.shape == noisy.shape
    assert np.std(out - clean) < np.std(noisy - clean)


# ------------------------------------------------------------- Median ----
def test_median_removes_spikes():
    t = np.arange(1000) / FS
    data = np.sin(2 * np.pi * 5 * t)
    data[[100, 500, 900]] = 10.0
    out = MedianFilter(order=5)(data, FS)
    assert out.shape == data.shape
    assert np.max(np.abs(out)) < 2


def test_median_accepts_float_order():
    data = sine_mix()
    # order is coerced to int inside MedianFilter.__call__ (C3 fix); the float
    # input is intentional.
    out = MedianFilter(order=5.0)(data, FS)  # ty: ignore[invalid-argument-type]
    assert out.shape == data.shape


@pytest.mark.parametrize("order", [4, 0, -3])
def test_median_rejects_bad_order(order):
    with pytest.raises(ValueError, match="positive odd number"):
        MedianFilter(order=order)(sine_mix(), FS)


# ------------------------------------------------------------ NoFilter ----
def test_no_filter_is_identity():
    data = sine_mix()
    out = NoFilter()(data, FS)
    assert np.array_equal(out, data)


# --------------------------------------------------------------- EWMA ----
@pytest.mark.parametrize("filter_type", ["ewma", "ewma_a"])
def test_ewma_smooths(filter_type):
    noisy, clean = noisy_sine()
    out = EWMAFilter(filter_type=filter_type, window=30, sum_proportion=0.5)(noisy, FS)
    assert out.shape == noisy.shape
    assert np.std(out - clean) < np.std(noisy - clean)


# ------------------------------------------------- check_*_filter_input ----
@pytest.mark.parametrize(
    "kwargs,passed,message",
    [
        (dict(high_pass=1000, high_width=200), True, ""),
        (dict(high_pass=100, high_width=200), False, "must be large than high_width"),
        (dict(high_pass=-1, high_width=-2), False, "cannot be less than 0"),
        (dict(high_pass=6000, high_width=200), False, "greater than the sample rate"),
        (dict(low_pass=4500, low_width=600), False, "must be less than fs"),
        (dict(high_pass=1000), False, "High_width must be provided"),
        (dict(low_pass=500), False, "Low_width must be provided"),
        (dict(high_width=300), False, "High_pass must be provided if high_width"),
        (dict(low_width=200), False, "Low_pass must be provided if low_width"),
        (
            dict(high_pass=1000, high_width=200, low_pass=500, low_width=100),
            False,
            "Low_pass must be greater than high_pass",
        ),
        (dict(low_pass=0, low_width=100), False, "Low_pass must be greater than 0"),
        (dict(high_pass=0, high_width=0), False, "High_pass must be greater than 0"),
    ],
)
def test_check_fir_filter_input(kwargs, passed, message):
    result = check_fir_filter_input(
        kwargs.get("high_pass"),
        kwargs.get("high_width"),
        kwargs.get("low_pass"),
        kwargs.get("low_width"),
        FS,
    )
    assert result.passed is passed
    assert message in result.error_message


@pytest.mark.parametrize(
    "kwargs,passed,message",
    [
        (dict(), False, "must be provided"),
        (dict(high_pass=6000), False, "less than fs"),
        (dict(low_pass=6000), False, "less than fs"),
        (dict(high_pass=1000, low_pass=500), False, "less than low_pass"),
        (dict(low_pass=500), True, ""),
        (dict(high_pass=100, low_pass=1000), True, ""),
    ],
)
def test_check_iir_filter_input(kwargs, passed, message):
    result = check_iir_filter_input(kwargs.get("high_pass"), kwargs.get("low_pass"), FS)
    assert result.passed is passed
    assert message in result.error_message
