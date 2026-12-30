"""Analysis-tier tests for ``analysis/current_clamp`` (CHUNK C8e).

Covers the ``CurrentClampAcquisition`` analyze -> data contract and the
``CurrentClampEpoch`` features -> tables pipeline on deterministic synthetic
sweeps plus the committed ABF fixtures, and pins the behavior fixed in this
chunk:

- ``analyze()`` stores ``sag_mv`` so the ``sag()`` plot line spans the steady
  state and the sag level (it used to end on NaN).
- A failed sag fit is not stored, so ``sag_decay()`` returns empty arrays and
  ``data()`` omits the ``sag_fit_*`` keys instead of raising on ``predict()``.
- Spike windows anchor at the inter-spike voltage minimum (the AHP
  recovery point) so every spike keeps its charging-phase context; very
  short (fused-burst) intervals keep a 5 ms minimum window that extends
  back into the previous AHP, each window ends where the next one begins,
  and ``prespike_velocity`` short-circuits to NaN for pre-threshold
  windows of fewer than two samples (the old last-``dV/dt <= 0`` search
  put burst-adapted windows on the spike's upstroke foot and crashed
  ``np.gradient`` on 1-sample pre-threshold windows -- BUG-37, visible on
  the committed burst ABF fixture).
- ``get_epoch_features`` tolerates epochs without a hyperpolarizing
  acquisition (the "Peak Deflection (mV)" column simply reads NaN) and
  ``fit_iv`` returns the all-NaN fit for empty input arrays.
- ``fi_fit`` fits every non-negative-amplitude step acquisition (the old
  ``Freq (Hz) <= Freq (Hz).max()`` selector was vacuous) and the ``iv_fit``
  window bounds are currents in pA, matching ``fit_iv``.
- BUG-40 (owner semantics): each spike's analysis window ends at the NEXT
  spike's threshold, so every window keeps its full AHP excursion (fall,
  trough and recovery) and windows may overlap (they extend past the next
  spike's window start). The end is floored at the spike's own inter-spike
  trough + 1 (BUG-39: on ~5 ms doublets the first spike's "AHP" used to
  read its own peak voltage, and threshold methods can fire before the
  previous trough on pulled-back windows), and a detected-but-dropped
  peak never bounds a window.

Synthetic sweeps reuse the deterministic builders from ``tests/exp_manager_test``
(10 kHz, baseline -70 mV, 100-500 ms pulse window).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clampsuite.analysis import AnalysisRegistry
from clampsuite.analysis.current_clamp.acq import (
    CurrentClampAcquisition,
    CurrentClampAcquisitionConfig,
)
from clampsuite.analysis.current_clamp.epoch import (
    CurrentClampConfig,
    CurrentClampEpoch,
)
from clampsuite.functions.current_clamp import ThresholdType
from clampsuite.functions.curve_fit import DExpDecay
from clampsuite.loader import ABFLoader, AcquisitionData
from clampsuite.preprocess.resample import BSpline
from tests.exp_manager_test import (
    BASELINE_MV,
    N_SAMPLES,
    _add_spike,
    _pulse_response,
    make_acq,
    make_epoch_acqs,
    ramp_trace,
    spike_trace,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "abf"
STEP_ABF = DATA_DIR / "2026_04_08_0002.abf"
RAMP_ABF = DATA_DIR / "2026_04_08_0003.abf"
BURST_ABF = DATA_DIR / "2026_04_10_0010.abf"

PULSE_START_INDEX = 1000
PULSE_END_INDEX = 5000
SAG_TRACE = _pulse_response(BASELINE_MV - 8.0, sag_amp=-4.0)


def analyze_acq(pulse_amp, array, **config_kwargs) -> CurrentClampAcquisition:
    """Build, register and analyze one synthetic acquisition."""
    acq = CurrentClampAcquisition(acq_data=make_acq(1, pulse_amp, array))
    acq.analyze(CurrentClampAcquisitionConfig(**config_kwargs))
    return acq


def make_epoch(acqs: dict[int, AcquisitionData]) -> CurrentClampEpoch:
    epoch = CurrentClampEpoch(CurrentClampConfig())
    epoch.load_acquisitions(0, acqs)
    epoch.analyze()
    epoch.features()
    return epoch


# ---------------------------------------------------------------------------
# Config + registry
# ---------------------------------------------------------------------------


def test_config_defaults_and_registry():
    config = CurrentClampAcquisitionConfig()
    assert config.analysis_key() == "current_clamp"
    assert config.min_spike_voltage == 0
    assert config.threshold_method == "piecewise"
    assert config.min_spikes == 1
    assert config.velocity_threshold == 0.0
    assert config.fit_sag_decay == 0
    assert config.fit_mem_tau == 0
    assert config.fraction_window == (0.5, 1.0)
    assert (
        AnalysisRegistry.get_acq_config("current_clamp")
        is CurrentClampAcquisitionConfig
    )
    assert AnalysisRegistry.get_acquisition("current_clamp") is CurrentClampAcquisition


# ---------------------------------------------------------------------------
# Subthreshold acquisition: analyze(None) + data contract
# ---------------------------------------------------------------------------


def test_analyze_none_uses_default_config():
    acq = analyze_acq(20.0, _pulse_response(BASELINE_MV + 2.0))
    variables = acq._analysis_variables
    assert variables["baseline_mv"] == pytest.approx(BASELINE_MV)
    assert variables["delta_v_mv"] == pytest.approx(2.0)
    assert variables["delta_v_index"] == 3000
    assert variables["freq_hz"] == 0.0
    assert np.isnan(variables["local_sfa"])
    assert np.isnan(variables["divisor_sfa"])
    assert np.isnan(variables["ai_sfa"])
    assert np.isnan(variables["adaptation"])
    assert np.isnan(variables["coefficient_of_variation"])
    assert variables["rebound_spike"] == 0
    assert np.isnan(variables["sag_index"])
    assert np.isnan(variables["mem_tau_min_index"])
    assert variables["sag_fit"] is None
    assert variables["mem_tau_fit"] is None
    # The fraction-window mean over the second half of a 400 ms pulse.
    assert variables["baseline_stability"] == pytest.approx(0.04020033333277695)


def test_subthreshold_data_contract():
    acq = analyze_acq(20.0, _pulse_response(BASELINE_MV + 2.0))
    acq_data, spk_data = acq.data()
    assert acq_data["delta_v_index"] == pytest.approx(300.0)  # ms
    assert acq_data["sag_mv"] != acq_data["sag_mv"]  # NaN for positive pulses
    assert acq_data["steady_state_sag_ratio"] != acq_data["steady_state_sag_ratio"]
    assert (
        acq_data["peak_deflection_sag_ratio"] != acq_data["peak_deflection_sag_ratio"]
    )
    assert acq_data["iei_fit_amplitude"] != acq_data["iei_fit_amplitude"]
    assert acq_data["epoch"] == 0
    assert acq_data["acq_number"] == 1
    assert acq_data["cycle"] == 0
    assert acq_data["pulse_amp_pa"] == 20.0
    assert all("sag_fit" not in key for key in acq_data)
    assert spk_data["spike_number"].size == 0
    assert spk_data["epoch"].size == 0

    samples, _ = acq.data(output_type="samples")
    assert samples["delta_v_index"] == 3000  # raw sample index

    formatted, spk_formatted = acq.data(format_keys=True)
    assert set(formatted) == {
        "Baseline (mV)",
        "Delta V (mV)",
        "Delta V (ms)",
        "Freq (Hz)",
        "Mem Tau Min (ms)",
        "Mem Tau Deltav (ms)",
        "Sag (mV)",
        "Sag (ms)",
        "Baseline Stability",
        "Rebound Spike",
        "Local SFA",
        "Divisor SFA",
        "AI SFA",
        "Adaptation",
        "Coefficient Of Variation",
        "Epoch",
        "Steady State Sag Ratio",
        "Peak Deflection Sag Ratio",
        "IEI Fit Amplitude",
        "IEI Fit Tau",
        "IEI Fit Offset",
        "Acq Number",
        "Cycle",
        "Pulse Amp (pA)",
    }
    assert formatted["Delta V (ms)"] == pytest.approx(300.0)
    assert set(spk_formatted) == {
        "Spike Number",
        "Epoch",
        "Acq Number",
        "Cycle",
        "Pulse Amp (pA)",
    }


def test_subthreshold_plot_helpers_are_empty():
    acq = analyze_acq(20.0, _pulse_response(BASELINE_MV + 2.0))
    for method in (acq.peaks, acq.ahps, acq.thresholds):
        x, y = method()
        assert x.size == 0 and y.size == 0
    assert acq.sag_ratio() != acq.sag_ratio()  # NaN for positive pulses
    assert acq.sag_ratio("steady_state") != acq.sag_ratio("steady_state")
    assert acq._sag() != acq._sag()
    assert acq.iei_fit() == {"amplitude": np.nan, "tau": np.nan, "offset": np.nan}


# ---------------------------------------------------------------------------
# Spiking acquisition (4 uniform spikes at 1500/2500/3500/4500)
# ---------------------------------------------------------------------------

SPIKES4 = [1500, 2500, 3500, 4500]


def test_spiking_frequency_and_sfa():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    assert acq["freq_hz"] == pytest.approx(4 / 0.4)  # 10 Hz
    # Uniform 100 ms inter-spike intervals: no adaptation signature.
    assert acq["local_sfa"] == pytest.approx(0.0, abs=1e-20)
    assert acq["divisor_sfa"] == pytest.approx(1.0, rel=1e-9)
    assert acq["ai_sfa"] == pytest.approx(0.0, abs=1e-15)
    # adaptation_index is ISI_1 / ISI_2 (was t_first / t_second, 0.15 / 0.25).
    assert acq["adaptation"] == pytest.approx(1.0, rel=1e-9)
    assert acq["coefficient_of_variation"] == pytest.approx(0.0, abs=1e-15)
    assert acq["rebound_spike"] == 0
    assert acq["baseline_stability"] == pytest.approx(0.15075124999791)


def test_spiking_delta_v_uses_first_spike_threshold():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    assert acq["delta_v_index"] == 1479
    assert acq["delta_v_mv"] == pytest.approx(7.499481772892054)
    x, y = acq.delta_v()
    np.testing.assert_allclose(x, [147.9, 147.9])
    np.testing.assert_allclose(y, [BASELINE_MV, BASELINE_MV + acq["delta_v_mv"]])


def test_spiking_plot_coordinates():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    x, y = acq.peaks()
    np.testing.assert_allclose(x, [150.0, 250.0, 350.0, 450.0])
    np.testing.assert_allclose(y, [30.0, 30.0, 30.0, 30.0])

    x, y = acq.thresholds()
    np.testing.assert_allclose(x, [147.9, 247.9, 347.9, 447.9])
    np.testing.assert_allclose(y, [-62.500518, -62.5, -62.5, -62.5], rtol=1e-6)

    # Every AHP is the true trough now: each window ends where the next
    # spike's window begins, so the trough is always inside (the first
    # spike's AHP used to be truncated to the pre-trough sample by the
    # next spike's "percentage" threshold end anchor).
    x, y = acq.ahps()
    np.testing.assert_allclose(x, [153.0, 253.0, 353.0, 453.0])
    np.testing.assert_allclose(y, [-67.5, -67.5, -67.5, -67.5], rtol=1e-6)

    x, y = acq.min_velocity()
    np.testing.assert_allclose(x, [152.1, 252.1, 352.1, 452.1])
    np.testing.assert_allclose(y, [-33.62069] * 4, rtol=1e-6)

    x, y = acq.max_velocity()
    np.testing.assert_allclose(x, [148.1, 248.1, 348.1, 448.1])
    np.testing.assert_allclose(y, [46.25] * 4)


def test_spiking_half_and_full_widths():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    x, y = acq.spike_half_widths()
    assert x.shape == (2, 4)
    assert (x[0] < x[1]).all()
    # BUG-40: windows end at the next spike's threshold, so the 10x
    # interpolation grid spans a longer window and the crossings shift by
    # fractions of a sample.
    np.testing.assert_allclose(
        x[0], [149.00098538, 249.00099099, 349.00099099, 449.00190385], rtol=1e-6
    )
    np.testing.assert_allclose(y, np.full((2, 4), -16.25), rtol=1e-4)

    x, y = acq.spike_widths()
    assert x.shape == (2, 4)
    np.testing.assert_allclose(x[0], [147.9, 247.9, 348.0, 448.0])
    np.testing.assert_allclose(x[1], [152.86, 252.86, 352.86, 452.86], rtol=1e-6)
    np.testing.assert_allclose(y, np.full((2, 4), -62.5), rtol=1e-4)


def test_spiking_derivative_is_inverted_gradient():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    x, y = acq.derivative()
    np.testing.assert_allclose(x, np.arange(N_SAMPLES) / 10.0)
    # The 20-sample spike rise climbs 4.625 mV per sample; the plot helper
    # negates the gradient, so the rise reads negative.
    assert y[1485] == pytest.approx(-4.625, abs=1e-9)
    assert y[1490] == pytest.approx(-4.625, abs=1e-9)


def test_spiking_windows_and_prespike_velocity():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    windows = [(s["start_index"], s["end_index"]) for s in acq._spikes]
    # BUG-40 owner semantics: each window ends at the NEXT spike's threshold
    # (2479/3479/4479; the last spike ends at the pulse end) so every window
    # keeps its full AHP excursion. Windows overlap: they extend past the
    # next spike's trough-anchored start (BUG-37).
    assert windows == [(1050, 2479), (1531, 3479), (2531, 4479), (3531, 5000)]
    # Every spike now has a real pre-threshold window (the mean dV/dt of
    # its AHP recovery + charging phase); the rise-anchored NaN quirk of
    # the old windowing is gone.
    prespike = [s["prespike_velocity_mV/ms"] for s in acq._spikes]
    assert prespike[0] == pytest.approx(0.06493914526161879)
    assert prespike[1] == pytest.approx(0.05139374618844274)
    assert prespike[2] == pytest.approx(0.05139374618845409)
    assert prespike[3] == pytest.approx(0.05139374618845409)


def test_spiking_iei_fit_nan_for_uniform_train():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    # Uniform ISIs give a flat 1/ISI signal: the SExpDecay bounds degenerate
    # (lower == upper for the amplitude) and the fit fails -> NaN parameters.
    assert acq.iei_fit() == {"amplitude": np.nan, "tau": np.nan, "offset": np.nan}


def test_iei_fit_recovers_decay_for_adapting_train():
    # Strictly increasing ISIs (0.06/0.08/0.10/0.12 s) -> decreasing 1/ISI;
    # four spikes only yield three IEIs, so the fit needs this fifth spike.
    acq = analyze_acq(150.0, spike_trace(150.0, [1200, 1800, 2600, 3600, 4800]))
    assert acq["freq_hz"] == pytest.approx(5 / 0.4)
    assert acq["adaptation"] == pytest.approx(0.06 / 0.08, rel=1e-9)
    assert acq["divisor_sfa"] == pytest.approx(0.5, rel=1e-9)
    params = acq.iei_fit()
    assert params["amplitude"] == pytest.approx(16.666666666666575, rel=1e-2)
    assert params["tau"] == pytest.approx(2.1077577823856557, rel=5e-2)
    assert params["offset"] == pytest.approx(6.0407044543525235, rel=5e-2)
    formatted, _ = acq.data()
    assert formatted["iei_fit_amplitude"] == pytest.approx(
        params["amplitude"], rel=1e-2
    )
    assert formatted["iei_fit_tau"] == pytest.approx(params["tau"], rel=5e-2)


def test_allen_institute_threshold_method():
    default = analyze_acq(150.0, spike_trace(150.0, SPIKES4))
    allen = analyze_acq(
        150.0, spike_trace(150.0, SPIKES4), threshold_method="allen_institute"
    )
    # BUG-38: the criterion (5% of the mean maximum velocity, in mV/ms) is
    # now converted to the mV/sample units of the stored derivative. On
    # this synthetic the AHP recovery slope (2.38 mV/ms) sits right at the
    # 5% gate (2.31 mV/ms), so the first-crossing criterion honestly fires
    # at the recovery onset for the later spikes; on real recordings the
    # recovery is far slower relative to the upstroke and the threshold
    # stays at the spike foot (verified on the burst fixture: every
    # threshold 5-8 samples before its peak).
    assert [s["threshold_index"] for s in allen._spikes] == [1479, 1530, 2530, 3530]
    # The third-derivative thresholds differ on the later spikes: with the
    # charging phase inside the window, third_derivative's walk-back stops
    # one sample earlier than the first-crossing criterion (BUG-37
    # windowing; the two methods used to agree at the rise onset).
    assert [s["threshold_index"] for s in default._spikes] == [1479, 2479, 3479, 4479]
    assert allen["freq_hz"] == pytest.approx(10.0)


def test_velocity_threshold_filters_all_spikes():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4), velocity_threshold=1e6)
    assert acq._spikes == []
    assert acq["freq_hz"] == 0.0
    for key in (
        "local_sfa",
        "divisor_sfa",
        "ai_sfa",
        "adaptation",
        "coefficient_of_variation",
    ):
        assert np.isnan(acq[key])
    # Without spikes delta V falls back to the fraction-window mean.
    assert acq["delta_v_index"] == 3000
    assert acq["delta_v_mv"] == pytest.approx(9.686886257735125)


def test_min_spike_voltage_filters_all_spikes():
    acq = analyze_acq(150.0, spike_trace(150.0, SPIKES4), min_spike_voltage=100.0)
    assert acq._spikes == []
    assert acq["freq_hz"] == 0.0
    assert acq["delta_v_mv"] == pytest.approx(9.686886257735125)


def test_single_spike_window():
    acq = analyze_acq(150.0, spike_trace(150.0, [2500]))
    assert [(s["start_index"], s["end_index"]) for s in acq._spikes] == [(1150, 5000)]
    assert acq["freq_hz"] == pytest.approx(2.5)
    assert acq["delta_v_index"] == 2479
    assert acq["delta_v_mv"] == pytest.approx(7.5, abs=1e-6)


def test_spike_window_clamped_at_pulse_start():
    # A spike one sample after the pulse start leaves no room for the
    # 10%-of-distance window; the clamped start keeps the analysis alive
    # (this crashed before the C8e window clamp).
    acq = analyze_acq(150.0, spike_trace(150.0, [1001]))
    assert len(acq._spikes) == 1
    start, end = acq._spikes[0]["start_index"], acq._spikes[0]["end_index"]
    assert start == 999  # min(1000 + int(1 * 0.1), 1001 - 2)
    assert end == PULSE_END_INDEX
    assert acq["freq_hz"] == pytest.approx(2.5)
    assert acq._spikes[0]["threshold_index"] in (999, 1000, 1001)


# ---------------------------------------------------------------------------
# Sag (hyperpolarizing pulse with a 4 mV transient, 8 mV steady deflection)
# ---------------------------------------------------------------------------


def test_sag_detection_and_membrane_tau():
    acq = analyze_acq(-50.0, SAG_TRACE)
    assert acq["sag_index"] == 1166
    assert acq["peak_deflection_mv"] == pytest.approx(-10.580726637385396)
    # analyze() now stores the sag size (peak deflection - delta V), so the
    # sag() plot line and data() agree (the second point used to be NaN).
    assert acq["sag_mv"] == pytest.approx(-2.5627284749549233)
    assert acq["delta_v_mv"] == pytest.approx(-8.017998162430473)
    assert acq["delta_v_index"] == 3000
    # membrane_time_constant_* return the tau itself: the sample count
    # after the pulse start at which the 1 - 1/e crossing occurs (owner
    # decision 2026-12-11); data() converts it to ms.
    assert acq["mem_tau_min_index"] == 23
    assert acq["mem_tau_deltav_index"] == 8
    assert acq["baseline_stability"] == pytest.approx(0.1608013333311078)


def test_sag_plot_line_spans_steady_state_to_sag_level():
    acq = analyze_acq(-50.0, SAG_TRACE)
    x, y = acq.sag()
    np.testing.assert_allclose(x, [116.6, 116.6])
    np.testing.assert_allclose(y, [-78.017998, -80.580727], rtol=1e-6)


def test_sag_ratio_variants():
    acq = analyze_acq(-50.0, SAG_TRACE)
    assert acq.sag_ratio() == pytest.approx(0.2422072285564878)
    assert acq.sag_ratio("steady_state") == pytest.approx(0.3196219833228411)
    positive = analyze_acq(20.0, _pulse_response(BASELINE_MV + 2.0))
    assert positive.sag_ratio() != positive.sag_ratio()  # NaN
    assert positive._sag() != positive._sag()  # NaN


def test_sag_decay_without_fit_is_empty():
    acq = analyze_acq(-50.0, SAG_TRACE, fit_sag_decay=0)
    x, y = acq.sag_decay()
    assert x.size == 0 and y.size == 0
    assert "sag_fit_amplitude" not in acq.data()[0]


def test_sag_fit_single_exponential():
    acq = analyze_acq(-50.0, SAG_TRACE, fit_sag_decay=1)
    fit = acq["sag_fit"]
    assert fit._fit_success
    params = fit.params
    assert params.amplitude == pytest.approx(-2.775582801618831, rel=1e-3)
    assert params.tau == pytest.approx(51.90216615899121, rel=1e-3)
    assert params.offset == pytest.approx(-77.99479640293345, rel=1e-3)

    x, y = acq.sag_decay()
    assert x.size == PULSE_END_INDEX - 1166
    assert x[0] == pytest.approx(116.6)
    assert y[0] == pytest.approx(-80.770379, rel=1e-3)

    acq_data, _ = acq.data()
    assert acq_data["sag_fit_amplitude"] == pytest.approx(params.amplitude, rel=1e-6)
    assert acq_data["sag_fit_tau"] == pytest.approx(params.tau, rel=1e-6)
    assert acq_data["sag_fit_offset"] == pytest.approx(params.offset, rel=1e-6)


def test_sag_fit_double_exponential():
    acq = analyze_acq(-50.0, SAG_TRACE, fit_sag_decay=2)
    fit = acq["sag_fit"]
    assert fit._fit_success
    x, y = acq.sag_decay()
    assert x.size == PULSE_END_INDEX - 1166
    assert y[0] == pytest.approx(-80.770379, rel=1e-3)
    acq_data, _ = acq.data()
    for key in (
        "sag_fit_amplitude_fast",
        "sag_fit_amplitude_slow",
        "sag_fit_tau_slow",
        "sag_fit_multiplier",
        "sag_fit_offset",
    ):
        assert key in acq_data
    assert acq_data["sag_fit_offset"] == pytest.approx(-77.99479640430927, rel=1e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_failed_sag_fit_is_not_stored():
    # A flat trace defeats the sag decay fit (degenerate bounds -> NaN
    # parameters). It must not be stored: sag_decay() would raise on
    # predict() and data() would carry useless NaN sag_fit_* columns.
    acq = analyze_acq(-50.0, np.full(N_SAMPLES, BASELINE_MV), fit_sag_decay=1)
    assert acq["sag_fit"] is None
    x, y = acq.sag_decay()
    assert x.size == 0 and y.size == 0
    assert all(not key.startswith("sag_fit") for key in acq.data()[0])
    # The sag geometry itself is still reported.
    assert acq["sag_index"] == PULSE_START_INDEX
    assert acq["peak_deflection_mv"] == 0.0


# ---------------------------------------------------------------------------
# Membrane tau curve fit (fit_mem_tau)
# ---------------------------------------------------------------------------


def test_mem_tau_fit_off_by_default():
    acq = analyze_acq(-50.0, SAG_TRACE)
    assert acq["mem_tau_fit"] is None
    x, y = acq.mem_tau_fit_curve()
    assert x.size == 0 and y.size == 0
    assert all(not key.startswith("mem_tau_fit") for key in acq.data()[0])


def test_mem_tau_fit_single_exponential():
    """The fit recovers the charging tau on the sag synthetic where the
    crossing estimates are corrupted by the onset sag step (0.8/2.3 ms
    against a true charging tau of 5 ms)."""
    acq = analyze_acq(-50.0, SAG_TRACE, fit_mem_tau=1)
    fit = acq["mem_tau_fit"]
    assert fit._fit_success
    assert fit.params.tau == pytest.approx(4.2381, rel=1e-3)
    assert fit.params.amplitude == pytest.approx(6.8796, rel=1e-3)
    assert fit.params.offset == pytest.approx(-80.8032, rel=1e-3)

    x, y = acq.mem_tau_fit_curve()
    assert x.size == 1166 - PULSE_START_INDEX
    assert x[0] == pytest.approx(100.0)
    assert y[0] == pytest.approx(fit.params.amplitude + fit.params.offset, rel=1e-6)

    acq_data, _ = acq.data()
    assert acq_data["mem_tau_fit_amplitude"] == pytest.approx(fit.params.amplitude)
    assert acq_data["mem_tau_fit_tau"] == pytest.approx(fit.params.tau)
    assert acq_data["mem_tau_fit_offset"] == pytest.approx(fit.params.offset)


def test_mem_tau_fit_double_exponential():
    """On the short trough window the double exponential degenerates
    towards a single one (multiplier ~ 1) but the fit succeeds and every
    parameter column reaches data()."""
    acq = analyze_acq(-50.0, SAG_TRACE, fit_mem_tau=2)
    fit = acq["mem_tau_fit"]
    assert isinstance(fit, DExpDecay)
    assert fit._fit_success
    assert fit.params.tau_slow == pytest.approx(4.2381, rel=1e-3)
    x, y = acq.mem_tau_fit_curve()
    assert x.size == 1166 - PULSE_START_INDEX
    acq_data, _ = acq.data()
    for key in (
        "mem_tau_fit_amplitude_fast",
        "mem_tau_fit_amplitude_slow",
        "mem_tau_fit_tau_slow",
        "mem_tau_fit_multiplier",
        "mem_tau_fit_offset",
    ):
        assert key in acq_data


def test_failed_mem_tau_fit_is_not_stored():
    """A response that reaches steady state within one sample leaves a
    one-sample fit window (the first-half minimum sits right after the
    onset sample): the fit is not stored instead of crashing or storing
    NaN parameters (the sag-fit contract)."""
    step = np.full(N_SAMPLES, BASELINE_MV)
    step[PULSE_START_INDEX] = BASELINE_MV - 7.9
    step[PULSE_START_INDEX + 1 : PULSE_END_INDEX] = BASELINE_MV - 8.0

    acq = analyze_acq(-50.0, step, fit_mem_tau=1)
    assert acq["mem_tau_fit"] is None
    x, y = acq.mem_tau_fit_curve()
    assert x.size == 0 and y.size == 0
    assert all(not key.startswith("mem_tau_fit") for key in acq.data()[0])
    # The crossing estimators still ran: the onset sample itself is the
    # first sample below the 1 - 1/e level, so tau reads 0.
    assert acq["mem_tau_min_index"] == 0
    assert acq["mem_tau_deltav_index"] == 0


def test_abf_mem_tau_fit():
    """The real -150 pA sweep: the fit over the trough window is well
    conditioned (r2 ~ 0.99) and sits above the crossing estimates
    (22.2/26.4 ms), which fire early on the noisy charge."""
    _, acqs = load_abf(STEP_ABF)
    sweep = CurrentClampAcquisition(acq_data=acqs[min(acqs)])
    sweep.analyze(CurrentClampAcquisitionConfig(fit_mem_tau=1))
    fit = sweep["mem_tau_fit"]
    assert fit._fit_success
    assert fit.params.tau == pytest.approx(33.20, rel=1e-2)
    assert fit.params.amplitude == pytest.approx(19.34, rel=1e-2)
    assert fit.params.offset == pytest.approx(-79.38, rel=1e-2)

    x, y = sweep.mem_tau_fit_curve()
    assert x.size == 9267 - 5000
    assert x[0] == pytest.approx(500.0)
    assert y[0] == pytest.approx(fit.params.amplitude + fit.params.offset, rel=1e-6)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_epoch_mem_tau_fit_columns_flow():
    """With ``fit_mem_tau`` enabled the fit parameters reach the Acq
    Parameters table and the epoch summary averages them like any other
    column."""
    acqs = {1: make_acq(1, -50.0, SAG_TRACE)}
    epoch = CurrentClampEpoch(
        CurrentClampConfig(
            acquisition_config=CurrentClampAcquisitionConfig(fit_mem_tau=1)
        )
    )
    epoch.load_acquisitions(0, acqs)
    epoch.analyze()
    epoch.features()

    row = epoch.df_dict["Acq Parameters"].iloc[0]
    assert row["Mem Tau Fit Tau"] == pytest.approx(4.2381, rel=1e-3)
    assert row["Mem Tau Fit Tau"] == pytest.approx(
        epoch.df_dict["Epoch Parameters"].iloc[0]["Mem Tau Fit Tau"]
    )


def test_rebound_spike_detection():
    rebound_array = SAG_TRACE.copy()
    _add_spike(rebound_array, 5200, BASELINE_MV)
    acq = analyze_acq(-50.0, rebound_array)
    assert acq["rebound_spike"] == 1
    assert acq["rebound_spike_start_index"] == 5200
    acq_data, _ = acq.data()
    assert acq_data["rebound_spike"] == 1
    assert acq_data["rebound_spike_start_index"] == pytest.approx(520.0)  # ms


# ---------------------------------------------------------------------------
# Epoch features (analyze -> features -> data contract)
# ---------------------------------------------------------------------------


def test_load_acquisitions_creates_acquisition_instances():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    epoch.load_acquisitions(3, make_epoch_acqs(0, 1))
    assert epoch.epoch_id == 3
    assert set(epoch._acquisitions) == {1, 2, 3, 4}
    for acq in epoch._acquisitions.values():
        assert isinstance(acq, CurrentClampAcquisition)
    assert epoch.analysis_key() == "current_clamp"
    assert AnalysisRegistry.get_epoch("current_clamp") is CurrentClampEpoch


def test_features_creates_three_tables():
    epoch = make_epoch(make_epoch_acqs(0, 1))
    assert set(epoch.df_dict) == {
        "Spike Parameters",
        "Acq Parameters",
        "Epoch Parameters",
    }
    assert len(epoch.df_dict["Acq Parameters"]) == 4
    # One row per detected spike (the 150 pA sweep carries three).
    assert len(epoch.df_dict["Spike Parameters"]) == 3


def test_spike_parameters_table():
    epoch = make_epoch(make_epoch_acqs(0, 1))
    spk = epoch.df_dict["Spike Parameters"]
    assert "HW (ms)" in spk and "FW (ms)" in spk
    np.testing.assert_allclose(
        spk["HW (ms)"], spk["HW Right (ms)"] - spk["HW Left (ms)"], rtol=1e-9
    )
    np.testing.assert_allclose(
        spk["FW (ms)"], spk["FW Right (ms)"] - spk["FW Left (ms)"], rtol=1e-9
    )
    assert list(spk["Spike Number"]) == [0, 1, 2]
    assert list(spk["Acq Number"]) == [2, 2, 2]
    np.testing.assert_allclose(spk["Peak (ms)"], [200.0, 300.0, 400.0])
    np.testing.assert_allclose(spk["Threshold (mV)"], [-62.5, -62.5, -62.5], rtol=1e-6)
    np.testing.assert_allclose(
        spk["HW (ms)"],
        [2.477871333476145, 2.4778713328713025, 2.4778254147813072],
        rtol=1e-6,
    )


def test_acq_parameters_table_merge():
    epoch = make_epoch(make_epoch_acqs(0, 1))
    acq_df = epoch.df_dict["Acq Parameters"]
    np.testing.assert_allclose(acq_df["Pulse Amp (pA)"], [20.0, 150.0, -50.0, 150.0])
    np.testing.assert_allclose(acq_df["Freq (Hz)"], [0.0, 7.5, 0.0, 0.0])
    np.testing.assert_allclose(
        acq_df["Delta V (mV)"], [2.0, 7.499999976, -8.017998162, 11.248125], rtol=1e-6
    )
    # Only the hyperpolarizing sweep carries sag values.
    sag = acq_df["Sag (mV)"]
    assert sag.iloc[2] == pytest.approx(-2.5627284749549233)
    assert np.isnan(sag.iloc[0]) and np.isnan(sag.iloc[1]) and np.isnan(sag.iloc[3])
    # The first spike of the spiking sweep was merged onto its acq row.
    row = acq_df.iloc[1]
    assert row["Spike Number"] == 0
    assert row["Peak (ms)"] == pytest.approx(200.0)
    assert row["Threshold (ms)"] == pytest.approx(197.9)
    # Non-spiking sweeps have no spike columns.
    assert np.isnan(acq_df.iloc[0]["Peak (ms)"])


def test_epoch_parameters_summary():
    epoch = make_epoch(make_epoch_acqs(0, 1))
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(150.0)
    assert row["Max Freq (Hz)"] == pytest.approx(7.5)
    # The spiking and ramp sweeps share 150 pA, so the per-cycle
    # max-frequency amplitude resolves to the first (spiking) sweep.
    assert row["Max Amp (pA)"] == pytest.approx(150.0)
    # Rheobase carries the first-spiking sweep's spike metrics along.
    assert row["Threshold (ms)"] == pytest.approx(197.9)
    assert row["HW (ms)"] == pytest.approx(2.477871333476145, rel=1e-6)


def test_epoch_parameters_fi_and_iv():
    epoch = make_epoch(make_epoch_acqs(0, 1))
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    # Only two non-negative-amplitude sweeps -> too few points for a
    # sigmoid fit -> NaN FI features.
    for key in ("FI Max Value", "FI Midpoint", "FI Slope", "FI Offset"):
        assert np.isnan(row[key])
    # I-V fit over the three non-spiking sweeps (20 / -50 / 150 ramp pA).
    assert row["Delta V (mV) Membrane Resistance"] == pytest.approx(
        93.15114488440499, rel=1e-6
    )
    assert row["Delta V (mV) Slope"] == pytest.approx(0.09315114488440498, rel=1e-6)
    assert row["Delta V (mV) Intercept"] == pytest.approx(-1.9826701828530233, rel=1e-6)
    # Sag features are pulled from the minimum-amplitude sweep.
    assert row["Sag (mV)"] == pytest.approx(-2.5627284749549233)
    assert row["Sag (ms)"] == pytest.approx(116.6)
    assert row["Peak Deflection Sag Ratio"] == pytest.approx(0.2422072285564878)
    assert row["Steady State Sag Ratio"] == pytest.approx(0.3196219833228411)
    assert row["Peak Deflection (mV)"] == pytest.approx(-10.580726637385396)
    assert row["Delta V (mV)"] == pytest.approx(-8.017998162430473)


def test_epoch_all_negative_amplitudes():
    acqs = {
        i: make_acq(i + 1, amp, _pulse_response(BASELINE_MV - 5.0))
        for i, amp in enumerate([-30.0, -60.0])
    }
    epoch = make_epoch(acqs)
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert np.isnan(row["Rheobase (pA)"])
    for key in ("FI Max Value", "FI Midpoint", "FI Slope", "FI Offset"):
        assert np.isnan(row[key])
    # Both sweeps deflect -5 mV: a flat I-V relation.
    assert row["Delta V (mV) Slope"] == pytest.approx(0.0, abs=1e-12)
    assert row["Delta V (mV) Intercept"] == pytest.approx(-5.0)
    assert row["Delta V (mV) Membrane Resistance"] == pytest.approx(0.0, abs=1e-9)
    # Sag size = peak deflection - delta V = 0 for this synthetic.
    assert row["Sag (mV)"] == pytest.approx(0.0, abs=1e-12)
    # Sag (ms) sits on the float-saturated plateau tail of the exponential
    # charge and is libm-sensitive; only assert the column exists.
    assert "Sag (ms)" in epoch.df_dict["Epoch Parameters"].columns


def test_epoch_all_spiking_amplitudes():
    acqs = {
        i: make_acq(
            i + 1, 150.0 + 50 * i, spike_trace(150.0 + 50 * i, [2000 + 500 * i])
        )
        for i in range(3)
    }
    epoch = make_epoch(acqs)
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(150.0)
    # Three spiking points -> still too few for the sigmoid fit.
    for key in ("FI Max Value", "FI Midpoint", "FI Slope", "FI Offset"):
        assert np.isnan(row[key])
    # No subthreshold sweep -> empty I-V selection -> all-NaN fit.
    for key in (
        "Delta V (mV) Membrane Resistance",
        "Delta V (mV) Slope",
        "Delta V (mV) Intercept",
    ):
        assert np.isnan(row[key])
    assert row["Max Freq (Hz)"] == pytest.approx(2.5)
    # All frequencies tie at 2.5 Hz, so idxmax keeps the first sweep's 150 pA.
    assert row["Max Amp (pA)"] == pytest.approx(150.0)
    # The sag columns exist but hold NaN without a hyperpolarizing sweep.
    assert np.isnan(row["Sag (mV)"])
    assert np.isnan(row["Peak Deflection (mV)"])


def test_epoch_all_subthreshold():
    acqs = {
        i: make_acq(i + 1, amp, _pulse_response(BASELINE_MV + amp * 0.04))
        for i, amp in enumerate([10.0, 20.0, -30.0])
    }
    epoch = make_epoch(acqs)
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert np.isnan(row["Rheobase (pA)"])
    assert len(epoch.df_dict["Spike Parameters"]) == 0
    # I-V over 10 / 20 / -30 pA with delta V = 4 % of the amplitude.
    assert row["Delta V (mV) Slope"] == pytest.approx(0.04, rel=1e-6)
    assert row["Delta V (mV) Membrane Resistance"] == pytest.approx(40.0, rel=1e-6)
    assert row["Sag (mV)"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# fi_fit / iv_fit direct (fit windows are currents, not times)
# ---------------------------------------------------------------------------

FI_DF = pd.DataFrame(
    {
        "Pulse Amp (pA)": [-50.0, 0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 280.0],
        "Freq (Hz)": [0.0, 0.0, 2.0, 5.0, 9.0, 14.0, 18.0, 21.0, 23.0],
    }
)


def test_fi_fit_recovers_sigmoid():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    features = epoch.fi_fit(FI_DF)
    assert list(features.columns) == [
        "FI Max Value",
        "FI Midpoint",
        "FI Slope",
        "FI Offset",
    ]
    row = features.iloc[0]
    assert row["FI Max Value"] == pytest.approx(23.855366, rel=1e-2)
    assert row["FI Midpoint"] == pytest.approx(144.69609, rel=1e-2)
    assert row["FI Slope"] == pytest.approx(45.867818, rel=1e-2)
    assert row["FI Offset"] == pytest.approx(0.0, abs=1e-6)


def test_fi_fit_ignores_negative_amplitudes():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    features = epoch.fi_fit(
        pd.DataFrame({"Pulse Amp (pA)": [-50.0], "Freq (Hz)": [0.0]})
    )
    assert np.isnan(features.iloc[0]["FI Max Value"])


def test_fi_fit_too_few_points_returns_nan():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    # Four non-negative points carry four parameters -> the curve-fit length
    # guard yields NaN (five spiking sweeps are needed for a real fit).
    features = epoch.fi_fit(
        pd.DataFrame(
            {
                "Pulse Amp (pA)": [0.0, 50.0, 100.0, 150.0],
                "Freq (Hz)": [0.0, 2.0, 5.0, 8.0],
            }
        )
    )
    assert np.isnan(features.iloc[0]["FI Max Value"])


IV_DF = pd.DataFrame(
    {
        "Pulse Amp (pA)": [-100.0, -50.0, 0.0, 50.0, 100.0],
        "Delta V (mV)": [-10.0, -5.0, 0.0, 5.0, 10.0],
    }
)


def test_iv_fit_linear_recovery():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    features = epoch.iv_fit(IV_DF)
    assert list(features.columns) == [
        "Delta V (mV) Membrane Resistance",
        "Delta V (mV) Slope",
        "Delta V (mV) Intercept",
    ]
    row = features.iloc[0]
    assert row["Delta V (mV) Slope"] == pytest.approx(0.1, rel=1e-9)
    assert row["Delta V (mV) Intercept"] == pytest.approx(0.0, abs=1e-9)
    assert row["Delta V (mV) Membrane Resistance"] == pytest.approx(100.0, rel=1e-9)


def test_iv_fit_window_bounds_are_currents():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    tilted = IV_DF.copy()
    tilted["Delta V (mV)"] = [-10.0, -10.0, 0.0, 5.0, 30.0]
    full = epoch.iv_fit(tilted).iloc[0]
    window = epoch.iv_fit(tilted, start=-50.0, end=50.0).iloc[0]
    # The full range fits the outlier; the pA-bounded window does not.
    assert full["Delta V (mV) Slope"] == pytest.approx(0.19, rel=1e-9)
    assert full["Delta V (mV) Intercept"] == pytest.approx(3.0, rel=1e-9)
    assert window["Delta V (mV) Slope"] == pytest.approx(0.15, rel=1e-9)
    assert window["Delta V (mV) Intercept"] == pytest.approx(-5.0 / 3.0, rel=1e-9)
    # start > every current -> empty selection -> all-NaN contract.
    outside = epoch.iv_fit(tilted, start=200.0, end=300.0).iloc[0]
    assert np.isnan(outside["Delta V (mV) Slope"])


def test_iv_fit_rectify():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    offset = IV_DF.copy()
    offset["Delta V (mV)"] = np.asarray(offset["Pulse Amp (pA)"]) * 0.1 - 5.0
    plain = epoch.iv_fit(offset).iloc[0]
    rectified = epoch.iv_fit(offset, rectify=True).iloc[0]
    assert plain["Delta V (mV) Slope"] == pytest.approx(0.1, rel=1e-9)
    assert plain["Delta V (mV) Intercept"] == pytest.approx(-5.0, rel=1e-9)
    # Folding |I| against |V| flattens the offset I-V relation.
    assert rectified["Delta V (mV) Slope"] == pytest.approx(
        0.05714285714285714, rel=1e-9
    )
    assert rectified["Delta V (mV) Intercept"] == pytest.approx(
        3.571428571428571, rel=1e-9
    )


def test_iv_fit_custom_column_prefix():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    df = pd.DataFrame(
        {
            "Pulse Amp (pA)": [-100.0, 0.0, 100.0],
            "Peak Deflection (mV)": [-10.0, 0.0, 10.0],
        }
    )
    features = epoch.iv_fit(df, column="Peak Deflection (mV)")
    assert list(features.columns) == [
        "Peak Deflection (mV) Membrane Resistance",
        "Peak Deflection (mV) Slope",
        "Peak Deflection (mV) Intercept",
    ]
    assert features.iloc[0][
        "Peak Deflection (mV) Membrane Resistance"
    ] == pytest.approx(100.0)


def test_iv_fit_empty_dataframe_returns_nan():
    epoch = CurrentClampEpoch(CurrentClampConfig())
    # An epoch where every acquisition spikes leaves no subthreshold rows;
    # fit_iv must return the all-NaN fit instead of crashing on min()/max().
    features = epoch.iv_fit(IV_DF.iloc[0:0])
    assert np.isnan(features.iloc[0]["Delta V (mV) Slope"])
    assert np.isnan(features.iloc[0]["Delta V (mV) Membrane Resistance"])


# ---------------------------------------------------------------------------
# Committed ABF fixtures (real recordings, offline)
# ---------------------------------------------------------------------------


def load_abf(path):
    loaded = ABFLoader(callback_func=lambda x: None).load_files([path])
    epoch_id = next(iter(loaded))
    return epoch_id, loaded[epoch_id]


def test_abf_step_single_sweep_features():
    _, acqs = load_abf(STEP_ABF)
    sweep = CurrentClampAcquisition(acq_data=acqs[min(acqs)])
    assert sweep.acq_data.pulse_amp == -150.0
    sweep.analyze(CurrentClampAcquisitionConfig())
    assert sweep["baseline_mv"] == pytest.approx(-56.6182751912983)
    assert sweep["delta_v_mv"] == pytest.approx(-21.550586419193145)
    assert sweep["delta_v_index"] == 10000
    assert sweep["sag_index"] == 9267
    assert sweep["peak_deflection_mv"] == pytest.approx(-23.581921913815798)
    assert sweep["mem_tau_min_index"] == 264
    assert sweep["mem_tau_deltav_index"] == 222
    assert sweep["baseline_stability"] == pytest.approx(1.7533948819359821)
    assert sweep["rebound_spike"] == 0
    assert sweep["freq_hz"] == 0.0
    assert sweep.sag_ratio() == pytest.approx(0.08613952255658036)
    assert sweep.sag_ratio("steady_state") == pytest.approx(0.09425894289417233)


def test_abf_step_epoch_features():
    epoch_id, acqs = load_abf(STEP_ABF)
    assert len(acqs) == 27  # -150 .. +500 pA in 25 pA steps
    epoch = CurrentClampEpoch(CurrentClampConfig())
    epoch.load_acquisitions(epoch_id, acqs)
    epoch.analyze()
    epoch.features()

    acq_df = epoch.df_dict["Acq Parameters"]
    assert len(acq_df) == 27
    # Sweeps from the rheobase (75 pA) up fire; the six hyperpolarizing and
    # the 0 pA sweeps do not.
    freqs = acq_df["Freq (Hz)"]
    assert int((freqs > 0).sum()) == 18
    assert freqs.max() == pytest.approx(28.0)
    hyper = acq_df[acq_df["Pulse Amp (pA)"] < 0]
    assert np.isfinite(hyper["Sag (mV)"]).all()

    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(75.0)
    assert row["Max Freq (Hz)"] == pytest.approx(28.0)
    assert row["Max Amp (pA)"] == pytest.approx(400.0)
    assert row["FI Max Value"] == pytest.approx(27.391962337999402, rel=1e-2)
    assert row["FI Midpoint"] == pytest.approx(143.6774400499045, rel=1e-2)
    assert row["FI Slope"] == pytest.approx(48.94016928556719, rel=1e-2)
    assert row["FI Offset"] == pytest.approx(0.0, abs=1e-6)
    assert row["Delta V (mV) Membrane Resistance"] == pytest.approx(
        151.70940280503183, rel=1e-2
    )
    assert row["Delta V (mV) Slope"] == pytest.approx(0.15170940280503184, rel=1e-2)
    assert row["Delta V (mV) Intercept"] == pytest.approx(-0.0245886235964754, abs=1e-3)
    # Exactly one sweep shows a rebound spike.
    assert row["Rebound Spike"] == pytest.approx(1 / 27)
    assert row["Rebound Spike Start (ms)"] == pytest.approx(1500.4)


def ramp_acq(number: int, start_pa: float, end_pa: float, peak_index: int):
    """A ramp from ``start_pa`` to ``end_pa`` with a spike 20 samples after onset."""
    array = ramp_trace()
    _add_spike(array, peak_index, array[peak_index - 20])
    data = make_acq(number, end_pa, array, seg_type="ramp")
    data.pulse_segments[0] = replace(data.pulse_segments[0], amp=start_pa)
    return data


@pytest.mark.parametrize(
    ("start_pa", "end_pa", "peak_index", "expected"),
    [
        (0.0, 300.0, 3000, 150.0),
        (0.0, 300.0, 2000, 75.0),
        (100.0, 300.0, 3000, 200.0),
        (-100.0, 300.0, 3000, 100.0),
    ],
)
def test_ramp_first_spike_current(start_pa, end_pa, peak_index, expected):
    """The pulse is samples 1000-5000, so a spike at 3000 is halfway up."""
    acq = CurrentClampAcquisition(ramp_acq(1, start_pa, end_pa, peak_index))
    acq.analyze(None)
    # The spike onset is 20 samples (0.5 % of the ramp) before its peak.
    assert acq.first_spike_current() == pytest.approx(expected, abs=2.5)


def test_ramp_first_spike_current_does_not_depend_on_the_sampling_rate():
    data = ramp_acq(1, 0.0, 300.0, 3000)
    raw = CurrentClampAcquisition(data)
    raw.analyze(None)
    expected = raw.first_spike_current()
    data.add_preprocessor(BSpline(order=2))
    assert data.acquisition.size == 2 * N_SAMPLES
    resampled = CurrentClampAcquisition(data)
    resampled.analyze(None)
    assert resampled.first_spike_current() == pytest.approx(expected, abs=0.2)


def test_first_spike_current_of_steps_and_silent_ramps():
    step = analyze_acq(150.0, spike_trace(150.0, [3000]))
    assert step.first_spike_current() == 150.0
    ramp = CurrentClampAcquisition(make_acq(1, 300.0, ramp_trace(), "ramp"))
    ramp.analyze(None)
    assert ramp.is_ramp and not step.is_ramp
    assert np.isnan(ramp.first_spike_current())


def test_ramp_rheobase_is_averaged_over_cycles():
    acqs = {1: ramp_acq(1, 0.0, 300.0, 2000), 2: ramp_acq(2, 0.0, 300.0, 3000)}
    for number, data in acqs.items():
        data.cycle = number
    row = make_epoch(acqs).df_dict["Epoch Parameters"].iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(112.5, abs=2.5)


def test_fi_fit_leaves_out_ramps():
    """A ramp in an epoch of steps changes neither the F-I fit nor rheobase."""
    amps = [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
    counts = [0, 0, 1, 4, 7, 8, 8]
    steps = {
        i: make_acq(i, amp, spike_trace(amp, [1500 + 400 * k for k in range(n)]))
        for i, (amp, n) in enumerate(zip(amps, counts, strict=True), start=1)
    }
    fi = ["FI Max Value", "FI Midpoint", "FI Slope", "FI Offset", "Rheobase (pA)"]
    expected = make_epoch(steps).df_dict["Epoch Parameters"][fi]
    assert expected.notna().all(axis=None)
    ramp = ramp_acq(8, 0.0, 1000.0, 3000)
    with_ramp = make_epoch({**steps, 8: ramp}).df_dict["Epoch Parameters"][fi]
    pd.testing.assert_frame_equal(with_ramp, expected)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_abf_ramp_epoch_completes():
    """The ramp fixture used to crash the analysis outright.

    Its 700 pA sweep fires a fused spike burst whose final inter-spike
    interval never repolarizes; the window clamp now keeps the analysis
    alive. The epoch has no hyperpolarizing sweep, so the sag features and
    the I-V fit (single subthreshold row) read NaN.
    """
    epoch_id, acqs = load_abf(RAMP_ABF)
    assert len(acqs) == 6  # 100 .. 700 pA ramps
    epoch = CurrentClampEpoch(CurrentClampConfig())
    epoch.load_acquisitions(epoch_id, acqs)
    epoch.analyze()
    epoch.features()

    acq_df = epoch.df_dict["Acq Parameters"]
    assert len(acq_df) == 6
    np.testing.assert_allclose(
        acq_df["Freq (Hz)"], [0.0, 9.0, 18.0, 21.0, 23.0, 24.0], atol=1e-9
    )
    # The 220 pA ramp fires a rebound spike after the pulse.
    assert acq_df["Rebound Spike"].iloc[1] == 1

    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    # The 220 pA sweep ramps from 100 pA and its first spike starts at 356.1 ms
    # (pulse 50-1050 ms): 100 + 120 * 0.3061.
    assert row["Threshold (ms)"] == pytest.approx(356.1)
    assert row["Rheobase (pA)"] == pytest.approx(136.732)
    assert row["Max Freq (Hz)"] == pytest.approx(24.0)
    assert row["Max Amp (pA)"] == pytest.approx(700.0)
    # Ramps have no F-I curve.
    for key in ("FI Max Value", "FI Midpoint", "FI Slope", "FI Offset"):
        assert np.isnan(row[key])
    # Single subthreshold row -> linregress NaN, no crash.
    assert np.isnan(row["Delta V (mV) Slope"])
    assert np.isnan(row["Peak Deflection (mV)"])
    assert np.isnan(row["Sag (mV)"])
    assert row["Rebound Spike"] == pytest.approx(1 / 6)
    assert row["Rebound Spike Start (ms)"] == pytest.approx(1050.4)


# ---------------------------------------------------------------------------
# Burst ABF fixture (real recording, offline; BUG-37 regression)
# ---------------------------------------------------------------------------

ALL_THRESHOLD_METHODS: list[ThresholdType] = [
    "third_derivative",
    "max_curvature",
    "method_vii",
    "method_ii",
    "first_derivative",
    "second_derivative",
    "legacy",
    "allen_institute",
    "percentage",
    "piecewise",
]


def test_abf_burst_ground_truth_on_the_500pa_sweep():
    """BUG-37 owner ground truth on the bursting fixture.

    The 500 pA sweep fires 27 spikes; its second spike (a doublet after a
    78-sample ISI) keeps the owner-verified 7-sample threshold-to-peak
    distance while its window now anchors at the AHP trough (5161) instead
    of the upstroke foot (5204), so the pre-threshold window carries the
    real charging dynamics instead of degenerating to 0-1 samples.
    """
    _, acqs = load_abf(BURST_ABF)
    acq = CurrentClampAcquisition(acq_data=acqs[max(acqs)])
    assert acq.acq_data.pulse_amp == 500.0
    acq.analyze(CurrentClampAcquisitionConfig())
    assert len(acq._spikes) == 27
    spike = acq._spikes[1]
    assert spike["peak_index"] == 5220
    assert spike["start_index"] == 5161  # AHP-trough anchor
    assert spike["threshold_index"] == 5213
    assert spike["peak_index"] - spike["threshold_index"] == 7
    assert spike["threshold_mv"] == pytest.approx(-38.940430557886444)
    assert spike["prespike_velocity_mV/ms"] == pytest.approx(1.3703566637428384)
    # Every spike keeps a real pre-threshold window on this sweep.
    assert all(np.isfinite(s["prespike_velocity_mV/ms"]) for s in acq._spikes)


def test_abf_burst_piecewise_threshold_is_unchanged():
    """The owner's preferred ``piecewise`` method places the threshold at
    the same sample as before the BUG-37 windowing change: the two-line
    intersection is insensitive to how much charging phase precedes the
    upstroke, so the fix only restores the pre-threshold context (verified
    spike-by-spike against the pre-change code during the BUG-37 trial)."""
    _, acqs = load_abf(BURST_ABF)
    acq = CurrentClampAcquisition(acq_data=acqs[max(acqs)])
    acq.analyze(CurrentClampAcquisitionConfig(threshold_method="piecewise"))
    spike = acq._spikes[1]
    assert spike["threshold_index"] == 5213
    assert spike["threshold_mv"] == pytest.approx(-38.940430557886444)
    assert spike["prespike_velocity_mV/ms"] == pytest.approx(1.3703566637428384)


def test_abf_burst_all_threshold_methods_complete():
    """BUG-37 regression: seven of the ten threshold methods used to crash
    with ``np.gradient``'s "Shape of array too small" ValueError on this
    file's bursting sweeps -- the windows started at the upstroke foot, the
    threshold landed one sample after the window start, and
    ``prespike_velocity`` gradiented a single sample. Every method now
    completes on every sweep."""
    _, acqs = load_abf(BURST_ABF)
    for method in ALL_THRESHOLD_METHODS:
        for acq_data in acqs.values():
            acq = CurrentClampAcquisition(acq_data=acq_data)
            acq.analyze(CurrentClampAcquisitionConfig(threshold_method=method))


# ---------------------------------------------------------------------------
# BUG-39: a close second spike must not truncate the first spike's AHP
# ---------------------------------------------------------------------------


def test_doublet_first_spike_keeps_its_ahp_trough():
    """BUG-39 regression: a ~6 ms doublet used to end the first spike's
    window at the second spike's pulled-back window start -- before the
    first spike's AHP trough -- so ``find_ahp`` reported a mid-fall sample
    (on the owner's 2026_06_26_0011.abf: values up to +47 mV, the spike's
    own peak, instead of the ~-46 mV trough). The window end now always
    contains the trough; the second spike's 5 ms minimum pre-peak window
    (BUG-37) is preserved, so the two windows overlap instead."""
    plateau = BASELINE_MV + 150.0 * 0.05  # -62.5 mV, the spike_trace plateau
    # Spike 1 fires 60 samples (6 ms) after spike 0: the inter-spike minimum
    # (the AHP trough at spike0+30) sits only 30 samples before spike 1's
    # peak, so BUG-37's 50-sample min-window pull-back reaches past it.
    acq = analyze_acq(
        150.0,
        spike_trace(150.0, [1500, 1560]),
        threshold_method="third_derivative",
    )
    s0, s1 = acq._spikes
    assert s0["peak_index"] == 1500
    assert s1["peak_index"] == 1560
    # Spike 1's window start is still pulled back to peak1 - 50 (BUG-37).
    assert s1["start_index"] == 1510
    # Spike 0's window ends at max(spike 1's threshold, trough + 1): the
    # third-derivative threshold fires at 1529, BEFORE the trough at 1530
    # (spike 1's pulled-back window starts on the AHP descent), so the
    # BUG-39 trough floor wins and keeps the AHP inside the window.
    assert s0["end_index"] == 1531
    assert s0["ahp_index"] == 1530
    assert s0["ahp_mv"] == pytest.approx(plateau - 5.0)  # -67.5 mV
    # Spike 1 (the last spike) keeps its own full AHP.
    assert s1["ahp_mv"] == pytest.approx(plateau - 5.0)
    # No next-spike upstroke inside any max-velocity window ("two peaks"):
    # the maximum-velocity sample sits at/before the spike's own peak.
    for spike in (s0, s1):
        assert (
            spike["threshold_index"]
            <= spike["max_velocity_index"]
            <= spike["peak_index"]
        )


def test_doublet_default_threshold_lands_after_the_trough():
    """The default (piecewise) threshold of a doublet's second spike sits on
    its upstroke, past the AHP trough, so the first window needs no floor."""
    acq = analyze_acq(150.0, spike_trace(150.0, [1500, 1560]))
    s0, s1 = acq._spikes
    assert s0["ahp_index"] == 1530
    assert 1530 < s1["threshold_index"] < s1["peak_index"]
    assert s0["end_index"] == s1["threshold_index"]


def test_five_ms_doublet_ahp_is_not_the_spike_peak():
    """BUG-39 worst case: a 5.0 ms ISI puts BUG-37's min-window pull-back
    one sample after the first peak, so the old contiguous-end rule made
    the first spike's window a single sample and its "AHP" read the peak
    voltage itself (the +43..+47 mV rows on the owner's file). The trough
    clamp restores the deepest surviving AHP sample."""
    acq = analyze_acq(150.0, spike_trace(150.0, [1500, 1550]))
    s0, s1 = acq._spikes
    # Pull-back floor: the window starts one sample after the previous peak.
    assert s1["start_index"] == 1501
    assert s0["end_index"] == 1530  # trough + 1 (the floor; spike 1's
    # threshold fires at/below the trough on this pulled-back window)
    assert s0["ahp_index"] == 1529
    # The second spike's 21-sample rise overwrites the trough sample at
    # 1530, so the deepest surviving fall sample is fall[28] of the
    # 30-sample linear fall from +30 to -67.5 mV.
    fall_last_step = (-67.5 - 30.0) / 29
    assert s0["ahp_mv"] == pytest.approx(30.0 + 28 * fall_last_step)
    assert s0["ahp_mv"] < 0  # never the +30 mV peak voltage


def test_dropped_peak_does_not_shrink_kept_windows():
    """A detected peak that fails the velocity filter is not a spike: window
    ends are assigned in ``_analyze_spikes`` from the KEPT spikes'
    thresholds only (BUG-40), so a dropped peak never bounds a window."""
    array = spike_trace(150.0, [1500, 3000])
    # A broad, low-velocity hump on the flat recovery tail: find_peaks
    # detects it (prominence ~3 mV >= 2) but its max dV/dt stays below the
    # 10 mV/ms velocity threshold, so it is detected but dropped.
    hump_center = 1800
    offsets = np.arange(-40, 41)
    array[hump_center + offsets] += 3.0 * np.exp(-(offsets**2) / (2 * 8.0**2))
    acq = analyze_acq(150.0, array, velocity_threshold=10.0)
    assert len(acq._spikes) == 2
    s0, s1 = acq._spikes
    # Spike 0's window ends at the kept spike's threshold, exactly as if
    # the hump had never been detected; its AHP trough is measured.
    assert s0["end_index"] == int(s1["threshold_index"]) == 2979
    assert s0["ahp_mv"] == pytest.approx(BASELINE_MV + 150.0 * 0.05 - 5.0)
