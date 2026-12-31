"""functions/current_clamp tests (C8a).

Covers the spike-feature functions against deterministic synthetic traces:
the ``Spike`` class end-to-end for every threshold method (including
``allen_institute``), the batch width/AUC/AHP helpers,
``dynamic_baseline_start``, the adaptation/SFA family, membrane
time-constant estimation and ``voltage_sag``.

The batch ``find_all_spk_thresholds`` helper was removed in C8a as dead
code (zero callers; the analysis tier drives thresholds through
``Spike``), so the threshold functions are exercised via
``Spike.analyze`` and direct calls instead.

Trace geometry (fs = 10 kHz, 0.1 ms per sample):

- baseline -70 mV, spikes peaking at +30 mV with a -75 mV AHP;
- rise: 21 samples (peak-20 .. peak) from -70 to +30 (5 mV/sample);
- fall: 30 samples (peak+1 .. peak+30) from +30 to -75;
- recovery: 100 samples back to -70 (tau = 20 ms).
"""

import numpy as np
import pytest

from clampsuite.functions.current_clamp import (
    SPIKE_PARAMS,
    Spike,
    adaptation_index,
    ai_sfa,
    coefficient_of_variation,
    divisor_sfa,
    dynamic_baseline_start,
    find_all_ahps,
    find_all_spk_auc,
    find_all_spk_widths,
    local_sfa,
    membrane_time_constant_deltav,
    membrane_time_constant_fit,
    membrane_time_constant_min,
    voltage_sag,
)
from clampsuite.functions.current_clamp.spike_auc import find_spk_auc
from clampsuite.functions.current_clamp.spike_threshold import (
    ThresholdFunctions,
    ThresholdType,
    derivative_threshold,
    legacy,
    percentage_threshold,
    piecewise_threshold,
)
from clampsuite.functions.current_clamp.spike_velocity import spk_velocity
from clampsuite.functions.current_clamp.spike_width import find_spk_width
from clampsuite.functions.curve_fit import DExpDecay

FS = 10000.0
N_SAMPLES = 6000
PULSE_START = 1000
PULSE_END = 5000
BASELINE_MV = -70.0
PEAK_MV = 30.0
AHP_MV = -75.0
PEAKS = np.array([2000, 3200, 4400])
RISE_START_OFFSET = 20  # rise begins 20 samples before the peak
FALL_END_OFFSET = 30  # fall ends 30 samples after the peak

# Threshold results for the first spike of ``spike_trace`` analyzed with
# ``Spike(v, 1000, 3200, 2000, FS).analyze(method)``. Values were verified
# against the trace geometry; they are deterministic, not tuned.
EXPECTED_THRESHOLDS: dict[ThresholdType, tuple[int, float]] = {
    "third_derivative": (1979, -70.0),
    "first_derivative": (1979, -70.0),
    "second_derivative": (1978, -70.0),
    "max_curvature": (1991, -15.0),
    "method_vii": (1979, -70.0),
    # method_ii is a curvature measure (dddv*dv - ddv**2)/dv**3 evaluated
    # where dv != 0. On a piecewise-linear rise the curvature is 0 along
    # the whole upstroke, so the argmax lands on the rise's first
    # zero-curvature sample (1983, 65% up the -70 -> +30 mV rise).
    "method_ii": (1983, -55.0),
    "percentage": (1979, -70.0),
    "piecewise": (1979, -70.0),
    "allen_institute": (1979, -70.0),
}


# ---------------------------------------------------------------------------
# Synthetic traces (deterministic, offline)
# ---------------------------------------------------------------------------


def _add_spike(array: np.ndarray, peak_index: int) -> None:
    """Superimpose a deterministic spike (rise, fall, AHP, recovery)."""
    array[peak_index - RISE_START_OFFSET : peak_index + 1] = np.linspace(
        BASELINE_MV, PEAK_MV, RISE_START_OFFSET + 1
    )
    array[peak_index + 1 : peak_index + FALL_END_OFFSET + 1] = np.linspace(
        PEAK_MV, AHP_MV, FALL_END_OFFSET
    )
    t = np.arange(1, 101)
    array[peak_index + FALL_END_OFFSET + 1 : peak_index + FALL_END_OFFSET + 101] = (
        AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    )


def spike_trace() -> np.ndarray:
    """Three identical spikes on a flat -70 mV baseline."""
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    for peak_index in PEAKS.tolist():
        _add_spike(array, peak_index)
    return array


def small_spike_trace() -> np.ndarray:
    """One 30 mV spike whose steepest dV/dt (1.5 mV/sample = 15 mV/ms)
    stays below the 20 mV/ms ``allen_institute`` criterion used in the
    fallback test."""
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    peak_index = 2000
    array[peak_index - RISE_START_OFFSET : peak_index + 1] = np.linspace(
        BASELINE_MV, -40.0, RISE_START_OFFSET + 1
    )
    array[peak_index + 1 : peak_index + FALL_END_OFFSET + 1] = np.linspace(
        -40.0, AHP_MV, FALL_END_OFFSET
    )
    t = np.arange(1, 101)
    array[peak_index + FALL_END_OFFSET + 1 : peak_index + FALL_END_OFFSET + 101] = (
        AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    )
    return array


def hyperpolarizing_trace(tau_ms: float, depth_mv: float) -> np.ndarray:
    """Exponential hyperpolarizing step response settling at ``-depth_mv``."""
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    t_ms = np.arange(PULSE_END - PULSE_START) / FS * 1000.0
    array[PULSE_START:PULSE_END] = BASELINE_MV - depth_mv * (1 - np.exp(-t_ms / tau_ms))
    return array


# ---------------------------------------------------------------------------
# Spike class
# ---------------------------------------------------------------------------


def test_spike_initialization_fills_spike_params_with_nan():
    spike = Spike(spike_trace(), 1000, 3200, 2000, FS)
    assert spike["peak_index"] == 2000
    assert spike["peak_mv"] == PEAK_MV
    assert spike["start_index"] == 1000
    assert spike["end_index"] == 3200
    for key in SPIKE_PARAMS:
        assert np.isnan(spike[key]), key


def test_spike_setitem_unknown_key_raises():
    spike = Spike(spike_trace(), 1000, 3200, 2000, FS)
    with pytest.raises(ValueError, match="Index not in Spike."):
        spike["not_a_key"] = 1


def test_spike_prespike_velocity_requires_threshold():
    spike = Spike(spike_trace(), 1000, 3200, 2000, FS)
    with pytest.raises(AttributeError, match="threshold must be found"):
        spike.prespike_velocity()


def test_spike_prespike_velocity_one_sample_window_is_nan():
    """A threshold one sample after the window start leaves a 1-sample
    pre-threshold window: ``np.gradient`` needs two samples, so
    ``prespike_velocity`` short-circuits to NaN instead of raising
    (BUG-37 killed whole analyses here on bursting recordings)."""
    spike = Spike(spike_trace(), 1978, 3200, 2000, FS)
    spike["threshold_index"] = 1979  # one sample after the window start
    spike.prespike_velocity()
    assert np.isnan(spike["prespike_velocity_mV/ms"])


def test_spike_analyze_all_threshold_methods():
    trace = spike_trace()

    for method, (expected_index, expected_mv) in EXPECTED_THRESHOLDS.items():
        spike = Spike(trace, 1000, 3200, 2000, FS)
        spike.analyze(method)
        data = spike.data()

        assert data["threshold_index"] == expected_index, method
        assert data["threshold_mv"] == expected_mv, method
        # The full feature set is populated and finite after analyze().
        for key in SPIKE_PARAMS:
            assert np.isfinite(data[key]), (method, key)
        # Structural invariants independent of the threshold method.
        assert data["hw_left_index"] < 2000 < data["hw_right_index"], method
        assert data["fw_left_index"] < 2000 < data["fw_right_index"], method
        # Half-width level is the midpoint between the method's threshold
        # and the peak (e.g. 7.5 mV for max_curvature's -15 mV threshold).
        assert data["hw_mv"] == pytest.approx((data["threshold_mv"] + PEAK_MV) / 2), (
            method
        )
        # Full width is measured at the method's threshold level itself.
        assert data["fw_mv"] == data["threshold_mv"], method
        assert data["ahp_index"] == 2030, method
        assert data["ahp_mv"] == AHP_MV, method
        assert data["min_velocity_index"] > 2000, method
        assert data["min_velocity_mv/ms"] < 0, method
        assert data["max_velocity_mv/ms"] == pytest.approx(50.0), method


def test_threshold_functions_cover_threshold_type():
    """Every advertised method resolves in the function registry."""
    for method in ThresholdType.__args__:
        assert method in ThresholdFunctions, method


def test_spike_threshold_falls_back_to_first_derivative():
    """The IndexError fallback keeps small spikes analyzable.

    ``derivative_threshold`` raises when no dV/dt sample exceeds the
    caller's criterion (20 mV/ms = 2 mV/sample at 10 kHz, above this
    trace's 1.5 mV/sample upstroke); ``find_threshold`` then retries with
    ``first_derivative``.
    """
    spike = Spike(small_spike_trace(), 1000, 3200, 2000, FS)
    spike.analyze("allen_institute", threshold_value=20.0)

    assert spike["threshold_index"] == 1979
    assert spike["threshold_mv"] == BASELINE_MV
    for key in SPIKE_PARAMS:
        assert np.isfinite(spike[key]), key


def test_spike_allen_institute_threshold_value_is_honored():
    """``derivative_threshold`` receives the caller's dV/dt criterion via
    the ``threshold_value`` keyword (fixed in the C8a follow-up; the
    parameter used to be named ``threshold``, so the value was silently
    swallowed by ``**kwargs``). The analysis tier passes 5% of the mean
    maximum velocity here."""
    trace = spike_trace()

    # Default (0.0): dV/dt first turns positive at the rise onset.
    default = Spike(trace, 1000, 3200, 2000, FS)
    default.analyze("allen_institute")
    assert default["threshold_index"] == 1979

    # 25 mV/ms is 2.5 mV/sample at 10 kHz: the central difference at the
    # rise onset is exactly 2.5, so the strict crossing lands one sample
    # into the rise.
    lowered = Spike(trace, 1000, 3200, 2000, FS)
    lowered.analyze("allen_institute", threshold_value=25.0)
    assert lowered["threshold_index"] == 1980

    # A criterion no sample can meet (60 mV/ms = 6 mV/sample, above the
    # 5 mV/sample rise) raises IndexError and falls back to
    # first_derivative.
    impossible = Spike(trace, 1000, 3200, 2000, FS)
    impossible.analyze("allen_institute", threshold_value=60.0)
    assert impossible["threshold_index"] == 1979


def test_spike_piecewise_threshold_at_window_start():
    """A window that starts mid-rise has no sub-5% dV/dt samples, so
    ``piecewise_threshold`` degenerates to the window start; the empty
    prespike window is short-circuited by ``prespike_velocity``'s
    start-index guard and records NaN (before C8e this went through the
    now-removed ``except ValueError`` fallback)."""
    trace = spike_trace()
    spike = Spike(trace, 1990, 3200, 2000, FS)  # starts 10 samples into the rise
    spike.analyze("piecewise")

    assert spike["threshold_index"] == 1990
    assert spike["threshold_mv"] == pytest.approx(-20.0)
    assert np.isnan(spike["prespike_velocity_mV/ms"])


@pytest.mark.parametrize(
    "dv",
    [
        # The fitted lines cross before the window (-1.3) ...
        [-2.0, -2.0, 11.0, 12.0, 13.0, 15.0, 16.0, 18.0],
        # ... and after the dV/dt peak (8.4, past the last sample).
        [-2.0, 1.0, 10.0, 10.0, 10.0, 14.0, 17.0],
    ],
)
def test_piecewise_threshold_crossing_outside_the_rise(dv):
    """A crossing outside window start..dV/dt peak is not a threshold; the
    last sample below 10% of the peak dV/dt is used instead."""
    start = 5
    derivatives = {"dv": np.array([0.0] * start + dv)}

    index = piecewise_threshold(derivatives, start, start + len(dv))

    assert index == start + 1


@pytest.mark.parametrize("fs", [10_000, 20_000, 50_000])
def test_piecewise_threshold_is_stable_under_noise(fs):
    """The default threshold stays within 0.2 ms of a known onset with 0.5 mV
    of white noise, at every sample rate."""
    onset_ms, rise_ms = 20.0, 0.8
    t = np.arange(0, 23, 1000 / fs)
    onset = round(onset_ms * fs / 1000)
    rise = np.clip((t - onset_ms) / rise_ms, 0, 1)
    trace = -60 + 0.3 * np.minimum(t, onset_ms) + 45 * (1 - np.cos(np.pi * rise))
    peak = onset + round(rise_ms * fs / 1000)
    rng = np.random.default_rng(0)

    errors_ms = []
    for _ in range(50):
        noisy = trace + rng.normal(0, 0.5, trace.size)
        spike = Spike(noisy, onset // 2, trace.size, peak, fs)
        spike.find_threshold("piecewise")
        errors_ms.append(abs(spike["threshold_index"] - onset) * 1000 / fs)

    assert max(errors_ms) <= 0.2


def test_spike_event_window():
    trace = spike_trace()

    # Without a threshold the event window spans start_index..end_index.
    spike = Spike(trace, 1000, 3200, 2000, FS)
    x, y = spike.event()
    assert np.allclose(x, np.arange(1000, 3200) / (FS / 1000))
    assert np.allclose(y, trace[1000:3200])

    # With a threshold the window starts 2 ms (20 samples at 10 kHz)
    # before the threshold, but never before start_index.
    spike.find_threshold("third_derivative")
    x, y = spike.event()
    assert x[0] == pytest.approx((1979 - 20) / (FS / 1000))
    assert len(x) == len(y) == 3200 - (1979 - 20)


def test_spike_set_end_index_shrinks_ahp_window():
    trace = spike_trace()
    spike = Spike(trace, 1000, 3200, 2000, FS)
    spike.analyze("third_derivative")

    # The AHP trough lies at peak+30 = 2030; ending the window at 2010
    # must move the AHP to the new window minimum.
    spike.set_end_index(2010)
    spike.find_ahp()
    assert spike["ahp_index"] == np.argmin(trace[2000:2010]) + 2000
    assert spike["ahp_mv"] == trace[spike["ahp_index"]]


def test_spike_acceleration():
    trace = spike_trace()
    spike = Spike(trace, 1000, 3200, 2000, FS)
    spike.analyze("third_derivative")

    # Peak acceleration sits on the upstroke, before the spike peak.
    assert 1980 <= spike["acceleration_index"] < 2000
    assert spike["acceleration_mV/ms2"] > 0


# ---------------------------------------------------------------------------
# Threshold function units (branches Spike cannot reach)
# ---------------------------------------------------------------------------


def _derivatives(dv: np.ndarray) -> dict[str, np.ndarray]:
    zeros = np.zeros_like(dv)
    return {"v": zeros, "dv": dv, "ddv": zeros, "dddv": zeros}


def test_derivative_threshold_crosses_criterion():
    dv = np.array([0.0, 1.0, 2.0, 6.0, 7.0])
    # ``threshold_value`` is in mV/ms (BUG-38): 50 mV/ms is 5 mV/sample at
    # the 10 kHz fs passed here. The first dV/dt above the criterion is
    # index 3; the function reports the sample before it.
    assert derivative_threshold(_derivatives(dv), 0, len(dv), FS, 50.0) == 2


def test_percentage_threshold_is_relative_to_window():
    dv = np.array([1.0, 2.0, 10.0, 3.0])
    # 5% of the in-window maximum (0.5) is first exceeded at index 0;
    # the function reports the sample before it, window-relative (no
    # +start correction).
    assert percentage_threshold(_derivatives(dv), 0, len(dv)) == -1


def test_piecewise_threshold_returns_peak_when_upstroke_missing():
    # Sub-5% dV/dt exists (post-peak fall) but the pre-peak segment never
    # drops below 10% -> degenerate to the in-window peak index.
    dv = np.array([100.0, 5.0, 4.0, 3.0])
    assert piecewise_threshold(_derivatives(dv), 0, len(dv)) == 0.0


def test_piecewise_threshold_degenerate_baseline_fit():
    # Only one sample below the 10% gate -> the baseline fit is
    # degenerate and the threshold is the last gated sample.
    dv = np.concatenate([[1.0], np.arange(20.0, 101.0)])
    assert piecewise_threshold(_derivatives(dv), 0, len(dv)) == 0.0


def test_legacy_threshold_uses_the_acceleration_gate():
    """``legacy`` locates the first sample before the velocity peak
    (found by ``find_peaks`` with a height gate of 6) where the
    acceleration drops below 0.3. The ``finally: peak = np.nan`` debug
    leftover that discarded this result was removed in the C8a
    follow-up."""
    dv = np.array([5.0, 9.0, 13.0, 13.05, 13.4, 13.45, 4.0])
    assert legacy(_derivatives(dv), 0, len(dv)) == 3


def test_legacy_threshold_falls_back_to_voltage_minimum():
    # No acceleration sample below the 0.3 gate before the velocity
    # peak -> the most negative voltage before it.
    dv = np.array([1.0, 4.0, 9.0, 4.0, 1.0])
    assert legacy(_derivatives(dv), 0, len(dv)) == 0


def test_legacy_threshold_falls_back_when_the_velocity_peak_is_too_early():
    """A dV/dt peak at index 1 leaves ``np.gradient(dv[:1])`` without the
    two samples it needs; the voltage-minimum fallback runs instead of
    raising an uncaught ValueError (BUG-37 hardening)."""
    dv = np.array([1.0, 9.0, 4.0, 3.0])
    assert legacy(_derivatives(dv), 0, len(dv)) == 0


def test_legacy_threshold_without_dvdt_peak_raises():
    # No dV/dt peak above the height gate -> IndexError, which
    # Spike.find_threshold translates into its first_derivative
    # fallback.
    dv = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    with pytest.raises(IndexError):
        legacy(_derivatives(dv), 0, len(dv))


def test_spike_legacy_uses_the_fallback_on_flat_baselines():
    # The standard trace's steepest dV/dt (5 mV/sample) never reaches
    # legacy's height gate of 6, so Spike falls back to
    # first_derivative.
    spike = Spike(spike_trace(), 1000, 3200, 2000, FS)
    spike.analyze("legacy")

    assert spike["threshold_index"] == 1979
    assert spike["threshold_mv"] == BASELINE_MV


# ---------------------------------------------------------------------------
# Widths
# ---------------------------------------------------------------------------


def test_find_spk_width_levels_and_order():
    trace = spike_trace()
    threshold_index = 1979
    hw_left, hw_right, hw_mv, fw_left, fw_right, fw_mv = find_spk_width(
        trace, threshold_index, 3200
    )

    # Half-width is measured from threshold to peak midpoint; full width
    # at the threshold level itself.
    assert hw_mv == pytest.approx((PEAK_MV + BASELINE_MV) / 2)
    assert fw_mv == BASELINE_MV
    assert threshold_index < hw_left < 2000 < hw_right < 2030
    assert threshold_index < fw_left < hw_left and fw_right > hw_right
    assert hw_right - hw_left == pytest.approx(24.8, abs=0.5)
    assert fw_right - fw_left == pytest.approx(48.7, abs=0.5)


def test_find_all_spk_widths_matches_single_spike_values():
    trace = spike_trace()
    thresholds = np.array([1978, 3178, 4378])
    widths = find_all_spk_widths(trace, thresholds, PULSE_END)

    assert sorted(widths) == sorted(
        [
            "hw_left_index",
            "hw_right_index",
            "hw_mv",
            "fw_left_index",
            "fw_right_index",
            "fw_mv",
        ]
    )
    for key in ("hw_left_index", "hw_right_index", "fw_left_index", "fw_right_index"):
        assert np.all(np.diff(widths[key]) > 0), key
    assert np.allclose(widths["hw_mv"], (PEAK_MV + BASELINE_MV) / 2)
    assert np.allclose(widths["fw_mv"], BASELINE_MV)
    # Identical spikes -> identical widths. The 10x interpolation grid
    # quantizes positions to 0.1 samples, hence the tolerance.
    assert np.allclose(np.diff(widths["hw_right_index"]), 1200.0, atol=0.1)
    assert np.allclose(np.diff(widths["fw_right_index"]), 1200.0, atol=0.1)


# ---------------------------------------------------------------------------
# AUC
# ---------------------------------------------------------------------------


def test_find_spk_auc_positive_and_partitioned():
    trace = spike_trace()
    auc, auc_left, auc_right = find_spk_auc(trace, 1979, 3200, 10000.0)

    assert auc > 0 and auc_left > 0 and auc_right > 0
    # Total area is partitioned at the interpolated peak.
    assert auc == pytest.approx(auc_left + auc_right, rel=1e-3)


def test_find_all_spk_auc_matches_single_spike_values():
    trace = spike_trace()
    thresholds = np.array([1978, 3178, 4378])
    auc = find_all_spk_auc(trace, thresholds, PULSE_END, 10000.0)

    assert sorted(auc) == ["auc", "auc_left", "auc_right"]
    assert np.all(auc["auc"] > 0)
    assert np.allclose(auc["auc"], auc["auc_left"] + auc["auc_right"], rtol=1e-3)
    # Identical spikes -> identical areas.
    assert np.allclose(np.diff(auc["auc"]), 0.0, atol=0.5)


@pytest.mark.parametrize("fs", [10000.0, 20000.0, 50000.0])
def test_find_spk_auc_is_in_mv_ms(fs):
    """The area was in mV * samples (BUG-74)."""
    # Triangle of 100 mV and 2 ms, from -40 mV: 100 mV * ms.
    time = np.arange(0, 10, 1000 / fs)
    trace = -40 + 100 * np.clip(1 - np.abs(time - 5), 0, None)
    start = int(round(4 * fs / 1000))
    areas = find_spk_auc(trace, start, trace.size, fs)
    assert areas == pytest.approx((100, 50, 50), rel=0.03)


# ---------------------------------------------------------------------------
# Velocities
# ---------------------------------------------------------------------------


def test_spk_velocity_extrema():
    trace = spike_trace()
    dv = np.gradient(trace)
    min_pos, min_val, max_pos, max_val = spk_velocity(dv, 1979, 3200, FS)

    # Rise slope is 5 mV/sample -> 50 mV/ms; fall slope -105/29 mV/sample.
    assert max_val == pytest.approx(50.0)
    assert 1980 <= max_pos <= 2000
    assert min_val == pytest.approx(-105 / 29 * (FS / 1000), rel=1e-2)
    assert 2000 < min_pos < 2030


def test_find_all_ahps_locates_the_trough():
    trace = spike_trace()
    ahp = find_all_ahps(trace, PEAKS, PULSE_END)

    assert sorted(ahp) == ["ahp_index", "ahp_mv"]
    assert np.all(ahp["ahp_index"] == PEAKS + FALL_END_OFFSET)
    assert np.allclose(ahp["ahp_mv"], AHP_MV)


# ---------------------------------------------------------------------------
# dynamic_baseline_start
# ---------------------------------------------------------------------------


def test_dynamic_baseline_start_after_repolarization():
    """ISI = repolarization -> recovery -> charging -> rise: the baseline
    window starts right after the last negative dV/dt sample (end of the
    repolarization)."""
    v = np.full(3200, BASELINE_MV)
    v[1000:1031] = np.linspace(PEAK_MV, AHP_MV, 31)  # repolarization
    t = np.arange(1, 101)
    v[1031:1131] = AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    v[1131:2980] = np.linspace(BASELINE_MV, -60.0, 1849)  # charging
    v[2980:3001] = np.linspace(-60.0, PEAK_MV, 21)  # rise

    assert dynamic_baseline_start(v, 0, 3000) == 1031
    assert dynamic_baseline_start(v, 1000, 3000) == 1031


def test_dynamic_baseline_start_flat_isi_anchors_at_the_trough():
    """The window starts at the inter-spike voltage minimum (the AHP
    recovery point), not at the rise onset: the flat baseline stretch is
    part of the charging phase and belongs in the window. (Before BUG-37
    the search for the last ``dV/dt <= 0`` sample ran to the rise onset,
    which on raw recordings let noise zero-crossings drag the window start
    onto the spike's upstroke foot.)"""
    v = np.full(3200, BASELINE_MV)
    v[1000:1031] = np.linspace(PEAK_MV, AHP_MV, 31)
    t = np.arange(1, 101)
    v[1031:1131] = AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    v[2980:3001] = np.linspace(BASELINE_MV, PEAK_MV, 21)

    assert dynamic_baseline_start(v, 0, 3000) == 1031


def test_dynamic_baseline_start_monotonic_isi_anchors_after_the_peak():
    """A monotonic (never-repolarizing) ISI has its voltage minimum right
    after the previous peak, so the whole interval becomes the charging
    window. (The old 33%-of-ISI fallback for intervals without a
    ``dV/dt <= 0`` sample is gone with the trough-anchored search
    (BUG-37).)"""
    v = np.linspace(BASELINE_MV, -60.0, 3000)
    assert dynamic_baseline_start(v, 0, 3000) == 1


def test_dynamic_baseline_start_window_offset_invariant():
    """The result must not depend on where the caller's window starts.
    (The gradient used to be sliced a second time, which hid the early
    ISI for any ``start_index > 0`` — fixed in the C8a follow-up; the
    analysis tier always calls with ``start_index > 0``.)"""
    v = np.full(3200, BASELINE_MV)
    v[1000:1031] = np.linspace(PEAK_MV, AHP_MV, 31)
    t = np.arange(1, 101)
    v[1031:1131] = AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    v[2980:3001] = np.linspace(BASELINE_MV, PEAK_MV, 21)

    assert dynamic_baseline_start(v, 0, 3000) == 1031
    assert dynamic_baseline_start(v, 1000, 3000) == 1031


# ---------------------------------------------------------------------------
# Adaptation / SFA family
# ---------------------------------------------------------------------------


def test_local_sfa_short_train_is_nan():
    assert np.isnan(local_sfa(np.array([0.1, 0.2])))
    assert np.isnan(local_sfa(np.array([])))


def test_local_sfa_zero_divisor_is_nan():
    # Identical event times -> every (isi_cut + isi_shift) is zero.
    assert np.isnan(local_sfa(np.array([0.1, 0.1, 0.1, 0.1])))


def test_local_sfa_value():
    event_times = np.array([0.2, 0.3, 0.5, 0.8])
    iei = np.diff(event_times)
    isi_cut, isi_shift = iei[:-1], iei[1:]
    expected = np.sum(
        (3 * (isi_cut - isi_shift) ** 2) / (isi_cut + isi_shift) ** 2
    ) / len(isi_cut)
    assert local_sfa(event_times) == pytest.approx(expected)


def test_divisor_sfa():
    assert divisor_sfa(np.array([0.2, 0.3, 0.5, 0.8])) == pytest.approx(0.1 / 0.3)
    assert np.isnan(divisor_sfa(np.array([0.2, 0.3])))
    assert np.isnan(divisor_sfa(np.array([])))


def test_ai_sfa_short_train_is_nan():
    assert np.isnan(ai_sfa(np.array([0.1, 0.2])))


def test_ai_sfa_zero_iei_train_is_nan():
    assert np.isnan(ai_sfa(np.array([0.1, 0.1, 0.1, 0.1])))


def test_ai_sfa_value():
    # ISIs 1, 2, 3: (1/3 + 1/5) / 2, whatever the start and the unit.
    slowing = np.array([2, 3, 5, 8])
    assert ai_sfa(slowing) == pytest.approx(4 / 15)
    assert ai_sfa(slowing * 0.1 + 7) == pytest.approx(4 / 15)
    assert ai_sfa(-slowing[::-1]) == pytest.approx(-4 / 15)


def test_ai_sfa_counts_pairs_of_zero_intervals_as_zero():
    # ISIs 0, 0, 1: (0 + 1) / 2.
    assert ai_sfa(np.array([1, 1, 1, 2])) == pytest.approx(0.5)


def test_adaptation_index():
    # First ISI over the second; the spike times themselves would give 0.2 / 0.3.
    assert adaptation_index(np.array([0.2, 0.3, 0.5])) == pytest.approx(0.5)
    assert adaptation_index(np.array([0.2, 0.3, 0.5]) + 10) == pytest.approx(0.5)
    assert np.isnan(adaptation_index(np.array([0.1, 0.2])))
    assert np.isnan(adaptation_index(np.array([])))


def test_coefficient_of_variation():
    event_times = np.array([0.2, 0.3, 0.5, 0.8])
    iei = np.diff(event_times)
    expected = np.std(iei) / np.mean(iei)
    assert coefficient_of_variation(event_times) == pytest.approx(expected)
    assert np.isnan(coefficient_of_variation(np.array([0.1, 0.2])))


# ---------------------------------------------------------------------------
# Membrane time constant
# ---------------------------------------------------------------------------


def test_membrane_time_constant_crossings():
    """tau is the first sample after pulse start where the deflection
    exceeds 1 - 1/e of its final depth -- the tau itself in samples. With
    tau = 15.05 ms at 10 kHz the 63.2% level is crossed between the
    15.0 ms and 15.1 ms samples -> 151. (Owner decision 2026-12-11
    reverts the C8a absolute-index offset, which made the produced
    "Mem Tau (ms)" column hold the absolute crossing time instead of the
    tau.)"""
    trace = hyperpolarizing_trace(tau_ms=15.05, depth_mv=10.0)

    assert membrane_time_constant_min(trace, PULSE_START) == 151
    assert membrane_time_constant_deltav(trace, -10.0, PULSE_START) == 151


def test_membrane_time_constant_scales_with_tau():
    trace = hyperpolarizing_trace(tau_ms=35.05, depth_mv=10.0)

    assert membrane_time_constant_min(trace, PULSE_START) == 351


def sagging_charge_trace() -> np.ndarray:
    """Charging transient (tau = 5 ms to -8 mV) plus a -4 mV sag
    transient (tau = 50 ms). The sag deflection is present from the onset
    sample, so the crossing estimators fire early (2.3 ms) while the fit
    recovers the charging tau."""
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    t_ms = np.arange(PULSE_END - PULSE_START) / FS * 1000.0
    array[PULSE_START:PULSE_END] = (
        BASELINE_MV - 8.0 * (1 - np.exp(-t_ms / 5.0)) - 4.0 * np.exp(-t_ms / 50.0)
    )
    return array


def test_membrane_time_constant_fit_recovers_the_tau():
    """The charging transient is a decaying exponential in absolute
    voltage (V(t) = V_ss + (V_0 - V_ss) * exp(-t / tau)), so the existing
    SExpDecay model fits it directly: amplitude = depth, tau = tau_ms,
    offset = steady state. The crossing estimate seeds the fit."""
    trace = hyperpolarizing_trace(tau_ms=15.05, depth_mv=10.0)
    tau0 = membrane_time_constant_min(trace, PULSE_START)

    fit = membrane_time_constant_fit(trace, PULSE_START, PULSE_END, FS / 1000.0, tau0)

    assert fit._fit_success
    assert fit.params.tau == pytest.approx(15.05, rel=1e-6)
    assert fit.params.amplitude == pytest.approx(10.0, rel=1e-6)
    assert fit.params.offset == pytest.approx(BASELINE_MV - 10.0, rel=1e-6)


def test_membrane_time_constant_fit_seed_is_clamped():
    """An onset-sample crossing (tau0 = 0, possible when the response
    steps within one sample) would seed tau = 0 and kill the fit; a guess
    beyond the window would be infeasible against scipy's tau bounds.
    Both are clamped and the fit still recovers the tau."""
    trace = hyperpolarizing_trace(tau_ms=15.05, depth_mv=10.0)

    for tau0 in (0.0, 1e6):
        fit = membrane_time_constant_fit(
            trace, PULSE_START, PULSE_END, FS / 1000.0, tau0
        )
        assert fit._fit_success
        assert fit.params.tau == pytest.approx(15.05, rel=1e-6)


def test_membrane_time_constant_fit_degenerate_window():
    """A fit window shorter than two samples (the peak deflection on the
    onset sample's successor) returns the unfitted object: the caller
    sees the standard failed-fit contract instead of an IndexError."""
    fit = membrane_time_constant_fit(
        hyperpolarizing_trace(tau_ms=15.05, depth_mv=10.0),
        PULSE_START,
        PULSE_START + 1,
        FS / 1000.0,
        5.0,
    )

    assert not fit._fit_success
    assert np.isnan(fit.params.amplitude)
    assert np.isnan(fit.params.tau)


def test_membrane_time_constant_fit_double_exponential():
    """``double=True`` fits DExpDecay. On a single-exponential transient
    the two components degenerate towards each other but tau_slow still
    carries the charging tau."""
    trace = hyperpolarizing_trace(tau_ms=15.05, depth_mv=10.0)
    tau0 = membrane_time_constant_min(trace, PULSE_START)

    fit = membrane_time_constant_fit(
        trace, PULSE_START, PULSE_END, FS / 1000.0, tau0, double=True
    )

    assert isinstance(fit, DExpDecay)
    assert fit._fit_success
    assert fit.params.tau_slow == pytest.approx(15.05, rel=1e-3)


def test_membrane_time_constant_fit_beats_the_crossings_under_sag():
    """On a sagging trace the crossing estimate fires early (the sag
    deflection is present from the onset sample: 2.3 ms against a true
    charging tau of 5 ms); the fit over the trough window blends the
    charge with the sag tail and lands close to the charging tau."""
    trace = sagging_charge_trace()
    sag = voltage_sag(trace, PULSE_START, PULSE_END)

    fit = membrane_time_constant_fit(
        trace,
        PULSE_START,
        int(sag["sag_index"]),
        FS / 1000.0,
        membrane_time_constant_min(trace, PULSE_START),
    )

    assert membrane_time_constant_min(trace, PULSE_START) == 23
    assert fit._fit_success
    assert fit.params.tau == pytest.approx(4.2381, rel=1e-3)
    assert fit.params.amplitude == pytest.approx(6.8796, rel=1e-3)
    assert fit.params.offset == pytest.approx(-80.8032, rel=1e-3)


# ---------------------------------------------------------------------------
# voltage_sag
# ---------------------------------------------------------------------------


def test_voltage_sag_finds_peak_deflection():
    """Sag response: -8 mV steady state plus a -4 mV transient that
    decays with tau = 50 ms; the most negative sample is the first pulse
    sample."""
    array = np.full(N_SAMPLES, BASELINE_MV, dtype=float)
    t_ms = np.arange(PULSE_END - PULSE_START) / FS * 1000.0
    array[PULSE_START:PULSE_END] = BASELINE_MV - 8.0 - 4.0 * np.exp(-t_ms / 50.0)

    sag = voltage_sag(array, PULSE_START, PULSE_END)

    assert sorted(sag) == ["peak_deflection_mv", "sag_index"]
    assert sag["sag_index"] == PULSE_START
    assert sag["peak_deflection_mv"] == pytest.approx(-12.0)


# ---------------------------------------------------------------------------
# dynamic_baseline_start: fused inter-spike intervals
# ---------------------------------------------------------------------------


def test_dynamic_baseline_start_fused_isi_clamps_to_before_peak():
    """A fused burst never repolarizes: the inter-spike voltage minimum is
    the sample before the peak, so the unclamped anchor would place the
    window start on the peak itself and crash np.gradient in
    Spike.find_threshold (seen on the committed ramp ABF fixture). The
    return value is clamped to peak_index - 2."""
    # Monotonically decreasing voltage up to the peak: the minimum is the
    # last pre-peak sample.
    v = np.linspace(0.0, -10.0, 51)
    assert dynamic_baseline_start(v, 0, 50) == 48

    # Healthy interval (flat baseline charging into the peak): the window
    # starts right after the previous peak -- the whole flat stretch is
    # charging phase (BUG-37 semantics).
    healthy = np.concatenate([np.zeros(50), np.linspace(0.0, 10.0, 50)])
    assert dynamic_baseline_start(healthy, 0, 99) == 1


def test_dynamic_baseline_start_ignores_noise_at_the_spike_foot():
    """BUG-37 regression: on raw recordings the last ``dV/dt <= 0`` sample
    sat at the foot of the next spike's upstroke (noise zero-crossings
    along the charging ramp), dragging the window start onto the threshold
    itself. The trough anchor is immune: the window starts at the AHP
    recovery point even when dV/dt keeps dipping non-positive right up to
    the rise."""
    v = np.full(3200, BASELINE_MV)
    v[1000:1031] = np.linspace(PEAK_MV, AHP_MV, 31)
    t = np.arange(1, 101)
    v[1031:1131] = AHP_MV + (BASELINE_MV - AHP_MV) * (1 - np.exp(-t / 20.0))
    # Charging ramp with deterministic noise that keeps dV/dt dipping <= 0
    # all the way to the rise onset.
    ramp = np.linspace(BASELINE_MV, -60.0, 1849)
    noise = np.tile(np.array([0.4, -0.4]), 1849 // 2 + 1)[:1849]
    v[1131:2980] = ramp + noise
    v[2980:3001] = np.linspace(-60.0, PEAK_MV, 21)

    assert dynamic_baseline_start(v, 0, 3000) == 1031


def test_dynamic_baseline_start_min_window_extends_into_the_previous_ahp():
    """``min_window_samples`` keeps a minimum number of pre-peak samples
    for very short ISIs by pulling the start back into the previous
    spike's AHP (the owner-accepted trade-off for fused bursts)."""
    # A 99-sample ISI whose AHP trough sits 43 samples before the peak.
    v = np.full(100, BASELINE_MV)
    v[0] = PEAK_MV  # previous spike's peak
    v[1:57] = np.linspace(PEAK_MV, AHP_MV, 56)  # descent to the trough
    v[57:100] = np.linspace(AHP_MV, PEAK_MV, 43)  # immediate rise
    # Without the minimum window the anchor sits at the rise onset.
    assert dynamic_baseline_start(v, 0, 99) == 57
    # With a 50-sample minimum the start is pulled back into the descent.
    assert dynamic_baseline_start(v, 0, 99, min_window_samples=50) == 49


def test_dynamic_baseline_start_never_precedes_the_previous_peak():
    """A minimum window longer than the ISI cannot pull the start before
    the previous spike's peak."""
    v = np.full(100, BASELINE_MV)
    v[0] = PEAK_MV
    v[1:57] = np.linspace(PEAK_MV, AHP_MV, 56)
    v[57:100] = np.linspace(AHP_MV, PEAK_MV, 43)
    assert dynamic_baseline_start(v, 0, 99, min_window_samples=500) == 1
