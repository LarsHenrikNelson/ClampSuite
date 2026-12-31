"""functions/evoked_psc tests (C13), on synthetic trains at 10 kHz."""

import numpy as np
import pytest

from clampsuite.functions.evoked_psc import (
    EvokedPSC,
    find_peak_window,
    fit_psc_decay,
)

FS = 10000.0
S_R_C = FS / 1000


@pytest.mark.parametrize(
    ("statistic", "direction", "expected_x", "expected_y"),
    [
        ("max", "positive", 90, 0.0),  # flat zero baseline wins the argmax
        ("max", "negative", 100, -5.0),
        ("mean", "negative", 145.0, None),
        ("median", "negative", 145.0, None),
    ],
)
def test_find_peak_window_statistics(statistic, direction, expected_x, expected_y):
    array = np.zeros(400)
    array[100:120] = -5.0
    peak_x, peak_y = find_peak_window(array, direction, 90, 200, statistic)
    assert peak_x == pytest.approx(expected_x)
    if expected_y is not None:
        assert peak_y == pytest.approx(expected_y)


def test_find_peak_window_mean_median_values():
    array = np.zeros(400)
    array[100:120] = -5.0
    _, mean_y = find_peak_window(array, "negative", 90, 200, "mean")
    _, median_y = find_peak_window(array, "negative", 90, 200, "median")
    assert mean_y == pytest.approx(np.mean(array[90:200]))
    assert median_y == pytest.approx(np.median(array[90:200]))


def test_find_peak_window_rejects_unknown_statistic_and_direction():
    array = np.zeros(10)
    with pytest.raises(ValueError, match="Statistic not recognized"):
        find_peak_window(array, "positive", 0, 10, "sum")  # ty: ignore[invalid-argument-type]
    # The direction branch used to fall through to an UnboundLocalError.
    with pytest.raises(ValueError, match="Direction not recognized"):
        find_peak_window(array, "up", 0, 10, "max")


# --- EvokedPSC --------------------------------------------------------------

BASELINE = -50.0
DELAY = 4.0  # pulse to onset, ms


def kernel(tau, rise=1.0, size=20000):
    """Response with a peak of exactly 1 and a time course that starts at 0."""
    y = kernel_shape(tau, rise, size)
    return y / y.max()


def kernel_shape(tau, rise=1.0, size=20000):
    x = np.arange(size) / S_R_C
    return (1 - np.exp(-x / rise)) * np.exp(-x / tau)


def train(pulses, amplitudes, tau=20.0, sign=-1, noise=0.0, size=20000, seed=0):
    trace = np.zeros(size)
    for pulse, amplitude in zip(pulses, amplitudes, strict=True):
        start = round((pulse + DELAY) * S_R_C)
        trace[start:] += amplitude * kernel(tau)[: size - start]
    random = np.random.default_rng(seed).normal(0, noise, size) if noise else 0.0
    return BASELINE + sign * trace + random


def analyze(trace, pulses, **kwargs):
    analysis = EvokedPSC(trace, FS, pulses, **kwargs)
    return analysis, analysis.analyze()


@pytest.mark.parametrize("sign", [-1, 1])
def test_single_response(sign):
    trace = train([200], [300], sign=sign)
    analysis, (response,) = analyze(trace, [200])
    assert analysis.direction == ("positive" if sign == 1 else "negative")
    assert analysis.baseline == pytest.approx(BASELINE)
    y = kernel(20.0)
    peak = int(y.argmax())
    assert response.peak_index == pytest.approx(2040 + peak, abs=1)
    assert response.amplitude == pytest.approx(300, rel=2e-3)
    assert response.tail == 0
    assert not response.failure
    low, high = np.interp([0.2, 0.8], y[: peak + 1], np.arange(peak + 1)) / S_R_C
    assert response.rise_time == pytest.approx(high - low, rel=1e-2)
    assert response.latency == pytest.approx(DELAY + low - (high - low) / 3, abs=0.05)
    assert response.latency == pytest.approx(DELAY, abs=0.3)
    assert response.decay_params()[0] == pytest.approx(20, rel=2e-2)
    assert response.decay_r2 > 0.999
    # The single pulse is integrated to the end of the trace.
    assert response.charge == pytest.approx(300 * y.sum() / S_R_C, rel=1e-2)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("isi", [20, 50, 100])
def test_overlapping_responses_are_measured_above_the_earlier_decay(isi, sign):
    pulses = [200 + i * isi for i in range(5)]
    amplitudes = [300, 220, 160, 130, 120]
    trace = train(pulses, amplitudes, sign=sign, noise=2.0)
    _, responses = analyze(trace, pulses)
    for response, amplitude in zip(responses, amplitudes, strict=True):
        assert response.amplitude == pytest.approx(amplitude, abs=8)
        assert response.latency == pytest.approx(DELAY, abs=0.6)
        assert response.decay_params()[0] == pytest.approx(20, rel=0.2)

    _, uncorrected = analyze(trace, pulses, subtract_tail=False)
    assert all(r.tail == 0 for r in uncorrected)
    if isi == 20:
        assert uncorrected[1].amplitude > 1.3 * amplitudes[1]


@pytest.mark.parametrize("isi", [100, 200])
def test_two_component_decay(isi):
    pulses = [200, 200 + isi]
    slow = train([200], [60], tau=150)
    trace = slow + train(pulses, [300, 150], tau=10) - BASELINE
    _, (first, second) = analyze(trace, pulses, curve_fit_decay=2)
    assert second.amplitude == pytest.approx(150, rel=1e-2)

    weighted, fast_tau, slow_tau, fraction = first.decay_params()
    assert weighted == pytest.approx(fraction * fast_tau + (1 - fraction) * slow_tau)
    if isi == 100:
        # Too short for a tau of 150 ms: limited to the length of the fit.
        assert 85 < slow_tau <= 100
        return
    assert fast_tau == pytest.approx(10, rel=2e-2)
    assert slow_tau == pytest.approx(150, rel=2e-2)
    # The amplitudes are those at the start of the fit.
    t = first.decay_start / S_R_C - 200 - DELAY
    fast, slow = (
        amplitude * np.exp(-t / tau) / np.max(kernel_shape(tau))
        for amplitude, tau in ((300, 10), (60, 150))
    )
    assert fraction == pytest.approx(fast / (fast + slow), abs=0.01)


def test_pulse_before_the_decay_starts_uses_the_last_level():
    trace = train([200, 220], [300, 100], tau=800)
    analysis, (_, second) = analyze(trace, [200, 220])
    tail = analysis.tail()[2200:]
    assert np.ptp(tail) == 0
    assert tail[0] == pytest.approx(trace[2180:2200].mean())
    assert second.amplitude == pytest.approx(100, rel=0.1)


@pytest.mark.parametrize("isi", [30, 100])
def test_stimulus_artifact_is_ignored(isi):
    """An electrical artifact larger than the response changes nothing."""
    pulses = [200, 200 + isi]
    trace = train(pulses, [300, 200], noise=1.0)
    with_artifact = trace.copy()
    for pulse in pulses:
        start = round(pulse * S_R_C)
        with_artifact[start : start + 5] += 3000
        with_artifact[start + 5 : start + 10] -= 3000
    _, expected = analyze(trace, pulses)
    _, responses = analyze(with_artifact, pulses)
    for response, clean in zip(responses, expected, strict=True):
        assert response.amplitude == clean.amplitude
        assert response.charge == clean.charge
        assert response.latency == clean.latency
        assert response.decay_params() == clean.decay_params()


def test_rise_hidden_by_the_artifact_window_is_not_measured():
    trace = train([200], [300])
    _, (expected,) = analyze(trace, [200])
    _, (response,) = analyze(trace, [200], artifact_window=DELAY + 1)
    assert np.isnan([response.latency, response.rise_time, response.rise_rate]).all()
    assert response.amplitude == expected.amplitude


def test_failure_keeps_the_decay_of_the_last_response():
    pulses = [200, 230, 260]
    _, responses = analyze(train(pulses, [300, 0, 100], noise=2.0), pulses)
    assert [r.failure for r in responses] == [False, True, False]
    failure = responses[1]
    assert abs(failure.amplitude) < 10
    assert np.isnan([failure.latency, failure.rise_time, failure.est_tau]).all()
    assert failure.decay_fit is None
    assert np.isnan(failure.decay_params()).all()
    assert responses[2].amplitude == pytest.approx(100, abs=8)


def test_noise_is_rarely_a_response():
    traces = np.random.default_rng(1).normal(0, 3, (200, 3000))
    failures = [analyze(t, [150], direction="negative")[1][0].failure for t in traces]
    assert np.mean(failures) > 0.97


def test_spontaneous_event_in_the_decay_does_not_move_the_next_response():
    pulses = [200, 300]
    trace = train([*pulses, 260], [300, 200, 60], tau=8, noise=1.0)
    _, responses = analyze(trace, pulses)
    assert responses[1].amplitude == pytest.approx(200, abs=6)


@pytest.mark.parametrize("statistic", ["mean", "median"])
def test_window_statistic(statistic):
    """The window after a contaminating fast current, e.g. for NMDA currents."""
    trace = train([200], [300], tau=200, sign=1)
    _, (response,) = analyze(
        trace, [200], peak_window=(45, 55), peak_statistic=statistic
    )
    expected = getattr(np, statistic)(trace[2450:2550]) - BASELINE
    assert response.peak_index == 2500
    assert response.amplitude == pytest.approx(expected)


def test_charge_uses_the_same_time_for_every_pulse():
    pulses = [200, 260, 500]
    trace = train(pulses, [300, 300, 300])
    _, responses = analyze(trace, pulses)
    assert [r.charge for r in responses] == pytest.approx(
        [responses[0].charge] * 3, 1e-2
    )
    _, short = analyze(trace, pulses, charge_window=20)
    y = kernel(20.0)[:160]
    assert short[0].charge == pytest.approx(300 * y.sum() / S_R_C, rel=1e-2)


def test_no_decay_fit():
    analysis, (response,) = analyze(train([200], [300]), [200], curve_fit_decay=0)
    assert response.decay_fit is None
    assert response.est_tau == pytest.approx(20, rel=0.1)
    x, y = analysis.decay(response)
    assert x.size == y.size == 0


def test_fit_psc_decay_needs_a_decay():
    x = np.arange(100.0)
    assert fit_psc_decay(x[:4], np.ones(4), 1) is None
    assert fit_psc_decay(x, -np.ones(100), 1) is None


@pytest.mark.parametrize(
    ("pulses", "kwargs", "message"),
    [
        ([], {}, "At least one pulse"),
        ([100, 100], {}, "must increase"),
        ([0], {}, "inside the trace"),
        ([5000], {}, "inside the trace"),
        ([100, 110], {"peak_window": (45, 55)}, "at 100 ms is empty"),
        ([100], {"direction": "up"}, "Direction not recognized"),
    ],
)
def test_evoked_psc_rejects_invalid_input(pulses, kwargs, message):
    with pytest.raises(ValueError, match=message):
        EvokedPSC(np.zeros(20000), FS, pulses, **kwargs)
