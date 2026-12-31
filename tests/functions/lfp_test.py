"""functions/lfp tests (C8d).

``functions/lfp/evoked.py`` holds the stripped-out computational core of
the not-yet-implemented LFP analysis class (owner note, C8d): the
functions are written as ``self``-style mixins over a host object that
provides ``filtered_array``, ``_pulse_start`` and ``s_r_c``.  A minimal
harness class stands in for that host.

Synthetic signals mirror the owner's ground truth for slice LFP
recordings from optogenetic stimulation: a **bimodal** response with the
low-amplitude fiber volley first and the much larger field response
second, both negative-going in the filtered trace (positive-going
responses produce the NaN not-found sentinel).  Noise is seeded
(``default_rng(42)``) because the field-potential gate compares the
largest positive excursion against the largest negative one; on a
perfectly flat zero baseline it degenerates the same way it would
without noise on real filtered data.
"""

from typing import Any

import numpy as np
import pytest

from clampsuite.functions.lfp import evoked as lfp_evoked


def psc_sexp(x, amplitude, rise_tau, decay_tau, risepower):
    """Event shape: a rise to a power times an exponential decay."""
    peak = (decay_tau / rise_tau) ** (rise_tau / (rise_tau - decay_tau))
    rise = (1 - np.exp(-x / rise_tau)) ** risepower
    return amplitude / peak * rise * np.exp(-x / decay_tau)


FS = 10000.0
S_R_C = FS / 1000


class LFPHarness:
    """Minimal host for the mixin functions (the attributes they touch)."""

    field_potential = lfp_evoked.field_potential
    find_fiber_volley = lfp_evoked.find_fiber_volley
    fiber_volley_sec = lfp_evoked.fiber_volley_sec
    find_slope_array_sec = lfp_evoked.find_slope_array_sec
    find_slope_start = lfp_evoked.find_slope_start
    find_slope_array = lfp_evoked.find_slope_array

    def __init__(self, filtered_array, pulse_start=0, s_r_c=S_R_C):
        self.filtered_array = filtered_array
        self._pulse_start = pulse_start
        self.s_r_c = s_r_c
        # The mixin functions write floats, NaN sentinels, sample indices
        # or slope arrays onto these attributes; Any mirrors the
        # duck-typed host object the functions are written against.
        self.fp_y: Any = None
        self._fp_x: Any = None
        self.fv_y: Any = None
        self._fv_x: Any = None
        self.max_x: Any = None
        self.max_y: Any = None
        self.slope_y: Any = None
        self._slope_x: Any = None


def bimodal_lfp(
    noise=0.0, fp_center=110, fv_center=30, size=600, invert=True, s_r_c=S_R_C
):
    """Fiber-volley dip (small) then field-response dip (large).

    ``psc_sexp`` builds positive bumps, so the dips come from negating
    the sum (``invert=True``); ``invert=False`` yields the positive-going
    variant used by the NaN-sentinel tests.  Centers are sample indices;
    the shapes are built in milliseconds against ``s_r_c``.
    """
    sig = np.zeros(size)
    seg = np.clip(np.arange(size) - fv_center, 0, None)
    sig += psc_sexp(seg / s_r_c, 1.2, 0.5, 2.0, 0.5)
    seg = np.clip(np.arange(size) - fp_center, 0, None)
    sig += psc_sexp(seg / s_r_c, 6.0, 1.5, 12.0, 0.5)
    if noise:
        sig = sig + np.random.default_rng(42).normal(0, noise, size)
    return -sig if invert else sig


def test_field_potential_finds_the_larger_negative_deflection():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness.field_potential()
    # The window [4.4, 20) ms contains both dips; the field response
    # (about -5.9 at sample ~134) dwarfs the fiber volley (-1.2).
    assert harness.fp_y == pytest.approx(-6.019008, abs=1e-3)
    assert harness._fp_x == 139


def test_field_potential_is_nan_for_positive_going_responses():
    harness = LFPHarness(bimodal_lfp(noise=0.05, invert=False))
    harness.field_potential()
    assert np.isnan(harness.fp_y)
    assert np.isnan(harness._fp_x)


def test_field_potential_is_nan_on_a_flat_window():
    harness = LFPHarness(np.zeros(400))
    harness.field_potential()
    assert np.isnan(harness.fp_y)
    assert np.isnan(harness._fp_x)


def test_find_fiber_volley_locates_the_first_deflection():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness.field_potential()
    harness.find_fiber_volley()
    # Ground truth: the volley precedes the field response and is much
    # smaller.
    assert harness._fv_x < harness._fp_x
    assert harness._fv_x == pytest.approx(35, abs=1)
    assert harness.fv_y == pytest.approx(-1.235939, abs=2e-3)
    assert abs(harness.fv_y) < abs(harness.fp_y) / 4


def test_find_fiber_volley_falls_back_to_the_windowed_minimum():
    # A 2-sample volley dip is too narrow for find_peaks' 0.5 ms width
    # criterion, which drives the fiber_volley_sec fallback.
    trace = np.zeros(600)
    trace[30:32] = 1.2  # narrow volley (a dip after negation)
    seg = np.clip(np.arange(600) - 110, 0, None)
    trace += psc_sexp(seg / S_R_C, 6.0, 1.5, 12.0, 0.5)
    harness = LFPHarness(-trace)
    harness.field_potential()
    assert harness._fp_x == pytest.approx(134, abs=2)
    harness.find_fiber_volley()
    assert harness.fv_y == pytest.approx(-1.2, abs=0.01)
    assert harness._fv_x == pytest.approx(30, abs=1)


def test_find_fiber_volley_nan_sentinel_for_a_missing_field_potential():
    # Both a NaN and a None _fp_x must produce the sentinel; before the
    # C8d guard reorder the None case crashed inside np.isnan.
    for missing in (np.nan, None):
        harness = LFPHarness(bimodal_lfp(noise=0.05))
        harness._fp_x = missing
        harness.find_fiber_volley()


def test_fiber_volley_sec_matches_the_find_peaks_path():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness._fp_x = 139
    fv_y, fv_x = harness.fiber_volley_sec()
    # Window [0.9 ms, fp - 4 ms) excludes the field response and keeps
    # the volley, so both paths agree on the volley minimum.
    assert fv_y == pytest.approx(-1.235939, abs=0.02)
    assert fv_x == pytest.approx(35, abs=3)
    assert isinstance(fv_x, int)


def test_fiber_volley_sec_close_field_potential_branch():
    # fp at 6 ms (< 7.4 ms) uses the tighter window ending 2 ms before
    # the field potential.
    harness = LFPHarness(bimodal_lfp())
    harness._fp_x = 60
    fv_y, fv_x = harness.fiber_volley_sec()
    assert fv_y == pytest.approx(-1.182, abs=0.05)
    assert fv_x == pytest.approx(33, abs=3)


def test_fiber_volley_sec_caps_the_window_at_49_ms():
    # fp at ~72 ms: the 4 ms-before-fp window would run past the volley
    # region, so it is capped at pulse + 49 ms.
    trace = np.zeros(1200)
    trace[30:32] = 1.2
    seg = np.clip(np.arange(1200) - 700, 0, None)
    trace += psc_sexp(seg / S_R_C, 6.0, 1.5, 12.0, 0.5)
    harness = LFPHarness(-trace)
    harness._fp_x = 724  # field-response dip at 700 + ~24 samples
    fv_y, fv_x = harness.fiber_volley_sec()
    assert fv_y == pytest.approx(-1.2, abs=0.01)
    assert fv_x == pytest.approx(30, abs=1)


def test_fiber_volley_sec_empty_window_returns_the_nan_sentinel():
    # fp at 2.5 ms leaves the window [0.9, 0.5) ms empty; this used to
    # crash on the min/argmin reduction and now returns (nan, nan).
    harness = LFPHarness(bimodal_lfp())
    harness._fp_x = 25
    fv_y, fv_x = harness.fiber_volley_sec()
    assert np.isnan(fv_y)
    assert np.isnan(fv_x)


def test_fiber_volley_sec_threshold_is_sample_rate_independent():
    # The close-fp threshold used to be a bare ``74`` in samples (7.4 ms
    # only at 10 kHz).  At 20 kHz a field potential at 6 ms took the far
    # branch, whose window ended before the volley and missed it; the
    # 7.4 ms threshold classifies it correctly.
    s_r_c = FS * 2 / 1000
    trace = bimodal_lfp(
        fp_center=int(6.0 * s_r_c), fv_center=int(3.0 * s_r_c), size=1200, s_r_c=s_r_c
    )
    harness = LFPHarness(trace, s_r_c=s_r_c)
    harness._fp_x = int(6.0 * s_r_c)
    fv_y, fv_x = harness.fiber_volley_sec()
    assert fv_y == pytest.approx(-1.182, abs=0.05)
    # Volley bottom sits ~0.55 ms (its psc time-to-peak) after the 3 ms
    # volley onset.


def test_find_slope_array_sec_normal_path():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness.find_slope_array_sec(139)
    # The volley window runs [0.9 ms, 4.9 ms); max_x is the tallest
    # excursion between the volley and the field potential.
    assert harness.max_x == pytest.approx(109, abs=1)
    assert harness.max_y == pytest.approx(0.049688, abs=5e-3)
    # Slope arrays are the middle 10-90 % of [max_x, w_end) and stay
    # aligned sample-for-sample.
    assert len(harness.slope_y) == len(harness._slope_x) == 24
    assert harness._slope_x[0] == 112
    assert harness._slope_x[-1] == 135
    assert harness.slope_y[0] == pytest.approx(-2.807809, abs=2e-3)


def test_find_slope_array_sec_close_field_potential_branch():
    # w_end at 6 ms (< 7.4 ms) shortens the volley window to 1.9 ms
    # before w_end; the volley still anchors w_start.
    trace = bimodal_lfp()
    harness = LFPHarness(trace)
    harness.find_slope_array_sec(60)
    w_start = int(np.argmin(trace[9:41])) + 9
    assert harness.max_x == int(np.argmax(trace[w_start:60])) + w_start
    n = 60 - harness.max_x
    n_first, n_last = int(n * 0.1), int(n * 0.9)
    assert len(harness.slope_y) == len(harness._slope_x)
    assert len(harness.slope_y) == n_last - n_first
    if n_last - n_first > 0:
        assert harness._slope_x[0] == harness.max_x + n_first
        assert np.array_equal(
            np.asarray(harness.slope_y),
            trace[harness._slope_x[0] : harness._slope_x[-1] + 1],
        )


@pytest.mark.parametrize("w_end", [np.nan, None])
def test_find_slope_array_sec_nan_or_none_w_end_sentinel(w_end):
    harness = LFPHarness(bimodal_lfp())
    harness.find_slope_array_sec(w_end)
    assert np.isnan(harness.max_x)
    assert np.isnan(harness.max_y)
    assert harness.slope_y == [np.nan]
    assert harness._slope_x == [np.nan]


def test_find_slope_array_sec_empty_volley_window_sentinel():
    # w_end at 2 ms makes the volley window end before it starts; this
    # used to crash on the argmin reduction and now reports the
    # not-found sentinel.
    harness = LFPHarness(bimodal_lfp())
    harness.find_slope_array_sec(20)
    assert np.isnan(harness.max_x)
    assert harness.slope_y == [np.nan]
    assert harness._slope_x == [np.nan]


def test_find_slope_array_sec_stays_aligned_at_the_array_end():
    # x_values used to be built one sample short (arange(size - 1)), so
    # a w_end at the array end misaligned _slope_x against slope_y.
    trace = bimodal_lfp()
    harness = LFPHarness(trace)
    harness.find_slope_array_sec(trace.size)
    n = trace.size - harness.max_x
    assert len(harness.slope_y) == len(harness._slope_x)
    assert len(harness.slope_y) == int(n * 0.9) - int(n * 0.1)
    assert harness._slope_x[-1] == harness.max_x + int(n * 0.9) - 1


def test_find_slope_start_picks_the_tallest_bump():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness._fv_x = 35
    harness._fp_x = 139
    harness.find_slope_start()
    assert harness.max_x == pytest.approx(109, abs=1)
    assert harness.max_y == pytest.approx(0.049688, abs=5e-3)


def test_find_slope_start_falls_back_one_ms_after_the_volley():
    # A strictly monotone stretch between the volley and w_end has no
    # find_peaks candidate -> max_x = fv_x + 1 ms.
    trace = bimodal_lfp()
    harness = LFPHarness(trace)
    harness._fv_x = 35  # inside the volley tail, before its recovery
    harness._fp_x = 50
    harness.find_slope_start()
    assert harness.max_x == 45
    assert harness.max_y == pytest.approx(trace[45])


def test_find_slope_array_slices_the_middle_of_the_slope_region():
    trace = bimodal_lfp(noise=0.05)
    harness = LFPHarness(trace)
    harness._fp_x = 139
    harness.max_x = 109
    harness.find_slope_array()
    expected_y = trace[109:140]
    assert np.array_equal(harness.slope_y, expected_y[3:27])
    assert np.array_equal(harness._slope_x, np.arange(109, 140)[3:27])
    assert harness._slope_x[0] == 112
    assert harness._slope_x[-1] == 135


def test_full_mixin_flow_on_a_bimodal_response():
    harness = LFPHarness(bimodal_lfp(noise=0.05))
    harness.field_potential()
    harness.find_fiber_volley()
    harness.find_slope_start()
    harness.find_slope_array()
    assert np.isfinite(harness.fp_y) and np.isfinite(harness.fv_y)
    # Volley first, then the slope start, then the field response.
    assert harness._fv_x < harness.max_x < harness._fp_x
    assert len(harness.slope_y) == len(harness._slope_x)
    assert harness._slope_x[0] >= harness.max_x
    assert harness._slope_x[-1] <= harness._fp_x
