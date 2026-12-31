"""functions/lfp tests (C14), on responses made of straight lines.

The fiber volley goes from 1 to 4 ms after the pulse with its peak at 2.5 ms. The
field potential starts at 5 ms and falls in a straight line to its peak at 11 ms, so
its slope is its amplitude / 6 ms.
"""

import numpy as np
import pytest

from clampsuite.functions.lfp.evoked import EvokedLFP
from clampsuite.preprocess.filter import FIRFilter

FS = 10000.0
LOWPASS = FIRFilter(order=301, low_pass=300, low_width=100)


def lfp(pulses=((100.0, 0.02, 0.06),), fs=FS, level=0.3, size_ms=250):
    """Trace with a ``(start, volley, field potential)`` response per pulse."""
    x = np.arange(int(size_ms * fs / 1000)) / fs * 1000
    trace = np.full(x.size, float(level))
    for start, volley, field in pulses:
        trace -= np.interp(x - start, [1, 2.5, 4], [0, volley, 0])
        trace -= np.interp(x - start, [5, 11, 30], [0, field, 0])
    return trace


def noise(sd, size, seed, lowpass=False):
    values = np.random.default_rng(seed).normal(0, sd, size + 1000)
    return (LOWPASS(values, FS) if lowpass else values)[500 : 500 + size]


def measure(trace, starts=(100,), fs=FS, **settings):
    return EvokedLFP(trace, fs, starts, **settings).analyze()


def assert_nothing_found(response):
    assert response.fp_index == response.fv_index == response.slope_start == -1
    assert response.fit_start == response.fit_end == -1
    values = (response.fp_amplitude, response.fv_amplitude, response.slope)
    assert np.isnan([*values, response.slope_ratio]).all()


@pytest.mark.parametrize("fs", [10000.0, 20000.0])
@pytest.mark.parametrize("sd", [0.0, 0.0005])
def test_known_response(fs, sd):
    trace = lfp(fs=fs)
    (r,) = measure(trace + noise(sd, trace.size, 1), fs=fs)
    s_r_c = fs / 1000
    assert r.fv_index / s_r_c == pytest.approx(102.5, abs=0.2)
    assert r.fv_amplitude == pytest.approx(-0.02, abs=0.001)
    assert r.fp_index / s_r_c == pytest.approx(111, abs=0.4)
    assert r.fp_amplitude == pytest.approx(-0.06, abs=0.0015)
    assert 104 <= r.slope_start / s_r_c <= 105
    assert r.slope == pytest.approx(-0.01, rel=0.02)
    assert r.slope_ratio == pytest.approx(0.5, rel=0.06)
    # 10 and 90 % of the amplitude, not of the samples from the slope start.
    assert r.fit_start / s_r_c == pytest.approx(105.6, abs=0.15)
    assert r.fit_end / s_r_c == pytest.approx(110.4, abs=0.15)


def test_slope_line_lies_on_the_trace():
    trace = lfp()
    analysis = EvokedLFP(trace, FS, [100])
    index, line = analysis.slope_line(analysis.analyze()[0])
    assert index.size > 40
    assert line == pytest.approx(trace[index])


def test_slope_starts_at_the_level_after_the_volley():
    # The volley only recovers to half of its amplitude: the field potential starts
    # at -0.01 and its slope is 0.05 mV in 6 ms.
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [1, 2.5, 4, 5, 11, 30], [0, -0.02, -0.01, -0.01, -0.06, 0])
    (r,) = measure(trace)
    assert trace[r.slope_start] == pytest.approx(-0.01)
    assert r.slope == pytest.approx(-0.05 / 6, rel=0.01)
    assert r.fp_amplitude == pytest.approx(-0.06)


def test_slope_start_without_a_bump_is_one_ms_after_the_volley():
    # The trace recovers for less than 0.5 ms after the volley.
    x = np.arange(2500) / 10 - 100
    trace = np.interp(
        x, [1, 2, 2.6, 2.7, 11, 30], [0, -0.02, -0.0199, -0.017, -0.06, 0]
    )
    (r,) = measure(trace)
    assert r.fv_index == 1020
    assert r.slope_start == 1030
    assert r.slope < 0


def test_volley_without_a_dip_is_the_mean_of_its_window():
    # A shoulder at -0.02 from 3 to 5 ms: the minimum of the window is at its end.
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [1, 3, 5, 11, 30], [0, -0.02, -0.021, -0.06, 0])
    (r,) = measure(trace)
    assert r.fv_is_mean
    # The window goes from 0.9 ms to 4 ms before the peak.
    assert r.fv_index == (1009 + 1070) // 2
    assert r.fv_amplitude == pytest.approx(trace[1009:1070].mean())
    assert r.slope_start == r.fv_index + 10
    assert r.slope == pytest.approx(-0.039 / 6, rel=0.02)
    # Its mean has to be above the noise as well.
    trace[:1000] += noise(0.002, 1000, 1)
    assert measure(trace)[0].fv_is_mean
    (r,) = measure(trace, fiber_volley_threshold=100)
    assert r.fv_index == -1 and not r.fv_is_mean


def test_missing_volley():
    # Known limit: the start of the field potential in the window gives a small mean.
    (r,) = measure(lfp([(100, 0, 0.06)]))
    assert r.fv_is_mean
    assert -0.005 < r.fv_amplitude < 0
    assert r.fp_amplitude == pytest.approx(-0.06)
    assert r.slope == pytest.approx(-0.01, rel=0.01)


def test_missing_volley_in_noise_rarely_gives_a_dip():
    clean = lfp([(100, 0, 0.06)])
    results = [measure(clean + noise(0.01, clean.size, i, True))[0] for i in range(50)]
    dips = [r.fv_index >= 0 and not r.fv_is_mean for r in results]
    assert np.mean(dips) <= 0.06


def test_volley_without_a_field_potential_is_not_a_field_potential():
    # At 4.4 ms the trace is still recovering from this late volley.
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [1, 3.5, 7], [0, -0.03, 0])
    assert_nothing_found(measure(trace)[0])


@pytest.mark.parametrize("trace", [np.zeros(2500), -lfp(level=0)])
def test_flat_and_positive_traces_give_nan(trace):
    assert_nothing_found(measure(trace)[0])


def test_response_with_a_larger_positive_deflection_gives_nan():
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [4, 8, 10, 12, 18], [0, 0.08, 0, -0.05, 0])
    assert_nothing_found(measure(trace)[0])


@pytest.mark.parametrize("lowpass", [False, True])
def test_noise_only_is_not_a_response(lowpass):
    found = [
        measure(noise(0.01, 2500, i, lowpass))[0].fp_index >= 0 for i in range(100)
    ]
    assert np.mean(found) <= 0.03


def test_small_responses_in_noise():
    # Noise of 0.01 mV (0.0025 after the filter) on a third of a usual response.
    clean = lfp([(100, 0.012, 0.025)])
    results = [measure(clean + noise(0.01, clean.size, i, True))[0] for i in range(50)]
    found = [r for r in results if r.fp_index >= 0]
    assert len(found) >= 47
    slopes = np.array([r.slope for r in found])
    assert np.nanmedian(slopes) == pytest.approx(-0.025 / 6, rel=0.2)
    assert np.mean(np.isnan(slopes)) < 0.05


def test_thresholds():
    trace = lfp() + noise(0.002, 2500, 3)
    (r,) = measure(trace, fiber_volley_threshold=20)
    assert r.fv_index == -1 and r.fp_index >= 0
    assert_nothing_found(measure(trace, field_potential_threshold=50)[0])


@pytest.mark.parametrize("sign", [-1, 1])
def test_artifact(sign):
    clean = lfp()
    trace = clean.copy()
    trace[1000:1005] += sign * np.array([5, 3, -2, 1, 0.5])
    (expected,) = measure(clean)
    (r,) = measure(trace)
    assert r == expected


def test_several_pulses():
    pulses = ((60, 0.02, 0.06), (110, 0.02, 0.03), (160, 0, 0), (210, 0.02, 0.09))
    results = measure(lfp(pulses), [60, 110, 160, 210])
    assert [r.pulse_index for r in results] == [600, 1100, 1600, 2100]
    fields = [r.fp_amplitude for r in results]
    assert fields == pytest.approx([-0.06, -0.03, np.nan, -0.09], nan_ok=True)
    slopes = [r.slope for r in results]
    assert slopes == pytest.approx([-0.01, -0.005, np.nan, -0.015], 1e-2, nan_ok=True)
    assert_nothing_found(results[2])


def test_a_pulse_with_no_room_for_a_response_gives_nan():
    # 3 ms to the next pulse, and 2 ms to the end of the trace.
    trace = lfp([(103, 0.02, 0.06)])
    results = measure(trace, [100, 103, 248])
    assert_nothing_found(results[0])
    assert results[1].fp_amplitude == pytest.approx(-0.06)
    assert_nothing_found(results[2])


def test_early_field_potential_uses_the_shorter_gap():
    # The peak is at 6 ms: with a gap of 4 ms the search ends before the volley.
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [1, 3, 4, 6, 20], [0, -0.02, 0, -0.06, 0])
    (r,) = measure(trace)
    assert r.fp_index == 1060
    assert r.fv_index == 1030 and not r.fv_is_mean
    (r,) = measure(trace, early_fiber_volley_gap=4)
    assert r.fv_is_mean


def test_narrow_volley_is_the_minimum_of_its_window():
    trace = lfp([(100, 0, 0.06)], level=0)
    trace[1030:1032] = [-0.02, -0.019]
    (r,) = measure(trace)
    assert r.fv_index == 1030


def test_slope_with_too_few_samples_is_nan():
    x = np.arange(2500) / 10 - 100
    trace = np.interp(x, [9.8, 10, 20], [0, -0.06, 0])
    (r,) = measure(trace)
    assert r.fp_amplitude == pytest.approx(-0.06)
    assert np.isnan(r.slope)


@pytest.mark.parametrize("name", ["field_potential_window", "fiber_volley_window"])
@pytest.mark.parametrize("window", [(5, 5), (-1, 5)])
def test_wrong_windows_raise(name, window):
    with pytest.raises(ValueError, match="window must"):
        EvokedLFP(lfp(), FS, [100], **{name: window})


@pytest.mark.parametrize(
    ("starts", "message"),
    [
        ([], "At least one"),
        ([100, 100], "must increase"),
        ([0], "inside the trace"),
        ([300], "inside the trace"),
    ],
)
def test_wrong_pulses_raise(starts, message):
    with pytest.raises(ValueError, match=message):
        EvokedLFP(lfp(), FS, starts)
