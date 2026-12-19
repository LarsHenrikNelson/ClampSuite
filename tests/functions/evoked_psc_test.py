"""functions/evoked_psc tests (C8d).

The module is the functions-tier surface for the future evoked-PSC
analysis class (the analysis tier is still a C2 stub, so nothing in the
package calls these yet).  Conventions:

- fs = 10 kHz; events are noiseless ``psc_sexp`` shapes on a zero
  baseline, so window statistics and amplitudes are exact;
- ``iterative_peak_prominence`` and the ``iterative_full_fit``
  single-pulse path are documented canaries: the module's own comment
  flags the prominence detector for rework, and the single-pulse crash
  pins the current two-pulse minimum.
"""

import numpy as np
import pytest

from clampsuite.functions.curve_fit.psc_fit import psc_sexp
from clampsuite.functions.evoked_psc import (
    CurveFitDataSExp,
    Event,
    EvokedPSC,
    find_peak_window,
    iterative_full_fit,
    iterative_peak_prominence,
    iterative_peak_window,
)

FS = 10000.0
S_R_C = FS / 1000


def two_event_trace():
    """Two -4 pA events (rise 1 ms, decay 15 ms) starting 8 ms after
    pulses at 20 ms and 80 ms."""
    trace = np.zeros(1200)
    for pstart_ms in (20.0, 80.0):
        seg = np.arange(trace.size) - int((pstart_ms + 8) * S_R_C)
        seg = np.clip(seg, 0, None)
        trace += psc_sexp(seg / S_R_C, -4.0, 1.0, 15.0, 0.5)
    return trace


def three_event_train():
    """Three -10 pA events onsetting at samples 200/800/1400."""
    trace = np.zeros(2000)
    for center in (200, 800, 1400):
        seg = np.clip(np.arange(trace.size) - center, 0, None)
        trace += psc_sexp(seg / S_R_C, -10.0, 1.0, 15.0, 0.5)
    return trace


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


def test_iterative_peak_window_finds_windowed_peaks_in_ms():
    events = iterative_peak_window(
        two_event_trace(),
        window_offset=2.0,
        window_size=10.0,
        pulse_starts=np.array([20.0, 80.0]),
        sample_rate=FS,
        baseline_size=10.0,
        statistic="max",
    )
    assert len(events) == 2
    # Window [22, 32) ms catches the first event's peak at ~30.1 ms; the
    # returned peak_x is converted back to milliseconds.
    assert events[0]["peak_x"] == pytest.approx(30.1, abs=0.11)
    assert events[0]["peak_y"] == pytest.approx(-3.9528, rel=1e-3)
    assert events[0]["amplitude"] == pytest.approx(3.9528, rel=1e-3)
    # The second event's pre-pulse baseline sits on the first event's
    # decay tail, so its amplitude is genuinely smaller.
    assert events[1]["peak_x"] == pytest.approx(90.1, abs=0.11)
    assert events[1]["peak_y"] == pytest.approx(-4.03, rel=1e-3)
    assert events[1]["amplitude"] == pytest.approx(3.8131, rel=1e-3)
    assert events[1]["amplitude"] < events[0]["amplitude"]


@pytest.mark.parametrize("statistic", ["mean", "median"])
def test_iterative_peak_window_mean_median_uses_the_window_midpoint(statistic):
    events = iterative_peak_window(
        two_event_trace(),
        window_offset=2.0,
        window_size=10.0,
        pulse_starts=np.array([20.0]),
        sample_rate=FS,
        statistic=statistic,
    )
    # Window [22, 32) ms -> midpoint 27 ms regardless of the trace.
    assert events[0]["peak_x"] == pytest.approx(27.0)
    expected = (
        np.mean(two_event_trace()[220:320])
        if statistic == "mean"
        else np.median(two_event_trace()[220:320])
    )
    assert events[0]["peak_y"] == pytest.approx(expected)


def test_iterative_peak_window_explicit_direction_matches_auto_detection():
    trace = two_event_trace()
    auto = iterative_peak_window(
        trace, 2.0, 10.0, np.array([20.0, 80.0]), FS, 10.0, "max", None
    )
    explicit = iterative_peak_window(
        trace, 2.0, 10.0, np.array([20.0, 80.0]), FS, 10.0, "max", "negative"
    )
    assert auto == explicit


def test_iterative_peak_prominence_detects_onsets_canary():
    # Documented canary: on a negative-going train find_peaks fires on
    # the inter-event onsets (where the trace crosses back toward
    # baseline), not the event peaks -- the first event is missed
    # entirely because its onset sits on a flat zero plateau.
    trace = three_event_train()
    events = iterative_peak_prominence(trace, height=-2.0, prominence=2.0, distance=100)
    assert [e["peak_x"] for e in events] == [800, 1400]
    for event in events:
        # peak_y is the residual tail of the previous event, not the
        # ~-6.4 pA event peak.
        assert event["peak_y"] == pytest.approx(-0.2, abs=0.1)
        # amplitude is |peak_y - left_base| where the left base enters
        # as its raw INDEX, not its sample value (part of the documented
        # brokenness; start_x stores that index).
        assert event["amplitude"] == pytest.approx(
            abs(event["peak_y"] - event["start_x"])
        )
    # Non-last events: rise_time is just the start_x index and end_x
    # subtracts the NEXT event's left base.
    assert events[0]["rise_time"] == events[0]["start_x"]
    assert events[0]["end_x"] == events[0]["peak_x"] - events[1]["start_x"]
    # Only the last event carries meaningful end_x/rise_time.
    assert events[1]["rise_time"] == events[1]["peak_x"] - events[1]["start_x"]
    assert events[1]["end_x"] > events[1]["peak_x"]


def test_iterative_full_fit_recovers_both_events():
    truth = [(-8.0, 1.0, 15.0, 0.5), (-5.0, 1.2, 12.0, 0.5)]
    trace = np.zeros(2000)
    for pstart_ms, (amp, rt, dt, rp) in zip((20.0, 80.0), truth):
        seg = np.clip(np.arange(trace.size) - int(pstart_ms * S_R_C), 0, None)
        trace += psc_sexp(seg / S_R_C, amp, rt, dt, rp)
    original = trace.copy()
    fits = iterative_full_fit(trace, np.array([20.0, 80.0]), 0.0, FS)
    assert len(fits) == 2
    for fit, (amp, rt, dt, rp) in zip(fits, truth):
        assert set(fit) == set(CurveFitDataSExp.__annotations__)
        assert fit["amplitude"] == pytest.approx(amp, rel=1e-3)
        assert fit["rise_tau"] == pytest.approx(rt, rel=1e-3)
        assert fit["decay_tau"] == pytest.approx(dt, rel=1e-2)
        assert fit["rise_power"] == pytest.approx(rp, rel=1e-3)
    # The fit works on a copy; the caller's array is untouched.
    assert np.array_equal(trace, original)


def test_iterative_full_fit_offset_shifts_the_fit_windows():
    # Onsets sit `offset` ms after their pulse starts, matching the
    # window convention documented on the function.
    truth = [(-8.0, 1.0, 15.0, 0.5), (-5.0, 1.2, 12.0, 0.5)]
    trace = np.zeros(2000)
    for pstart_ms, (amp, rt, dt, rp) in zip((20.0, 80.0), truth):
        seg = np.clip(np.arange(trace.size) - int((pstart_ms + 2.0) * S_R_C), 0, None)
        trace += psc_sexp(seg / S_R_C, amp, rt, dt, rp)
    fits = iterative_full_fit(trace, np.array([20.0, 80.0]), 2.0, FS)
    assert len(fits) == 2
    for fit, (amp, rt, dt, rp) in zip(fits, truth):
        assert fit["amplitude"] == pytest.approx(amp, rel=5e-2)
        assert fit["rise_tau"] == pytest.approx(rt, rel=5e-2)
        assert fit["decay_tau"] == pytest.approx(dt, rel=5e-2)
        assert fit["rise_power"] == pytest.approx(rp, abs=5e-2)


def test_iterative_full_fit_requires_two_pulses_canary():
    trace = two_event_trace()[:400]
    with pytest.raises(ValueError, match="zero-size array"):
        iterative_full_fit(trace, np.array([20.0]), 0.0, FS)


def test_evoked_psc_stub_state():
    data = np.arange(10.0)
    obj = EvokedPSC(
        data=data,
        sample_rate=FS,
        pulse_starts=[1.0, 2.0],
        start=0.5,
        end=9.5,
    )
    assert obj.data is data
    assert obj.sample_rate == FS
    assert obj.pulse_starts == [1.0, 2.0]
    assert obj.start == 0.5
    assert obj.end == 9.5
    # Unimplemented stub: analyze() is a no-op placeholder (the missing
    # `self` that made instances crash used to hide this).
    assert obj.analyze() is None


def test_event_typed_dict_core_keys():
    # The Event TypedDict requires the core triple; the extras are
    # non-total and only populated by some detectors.
    assert Event.__required_keys__ == frozenset({"peak_x", "peak_y", "amplitude"})
    assert Event.__optional_keys__ == frozenset(
        {"baseline", "start_x", "rise_time", "end_x"}
    )
    event: Event = {"peak_x": 1.0, "peak_y": -2.0, "amplitude": 2.0}
    assert event["amplitude"] == pytest.approx(2.0)
