"""Tests of the current ramp analysis (CHUNK C9b).

The synthetic ramps last from 100 to 500 ms (samples 1000-5000 at 10 kHz). Without
spikes the voltage rises linearly by 15 mV and decays with a time constant of 10 ms
afterwards.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clampsuite.analysis.ramp.acq import RampAcquisition, RampAcquisitionConfig
from clampsuite.analysis.ramp.epoch import RampConfig, RampEpoch
from clampsuite.loader import ABFLoader, AcquisitionData, PulseSegment
from clampsuite.preprocess.resample import BSpline
from tests.exp_manager_test import (
    N_SAMPLES,
    _add_spike,
    make_acq,
    make_epoch_acqs,
    ramp_trace,
)

RAMP_ABF = Path(__file__).resolve().parents[1] / "data/abf/2026_04_08_0003.abf"


def ramp_data(
    peaks=(), start_pa: float = 0.0, end_pa: float = 300.0, number: int = 1, trace=None
) -> AcquisitionData:
    """A ramp whose spikes start 20 samples (0.5 % of the ramp) before the peaks."""
    array = ramp_trace() if trace is None else trace
    for peak in peaks:
        _add_spike(array, peak, array[peak - 20])
    data = make_acq(number, end_pa, array, seg_type="ramp")
    data.pulse_segments[0] = replace(data.pulse_segments[0], amp=start_pa)
    return data


def analyze(data: AcquisitionData, **config) -> RampAcquisition:
    acq = RampAcquisition(data)
    acq.analyze(RampAcquisitionConfig(**config))
    return acq


def make_epoch(*acqs: AcquisitionData) -> RampEpoch:
    epoch = RampEpoch(RampConfig())
    epoch.load_acquisitions(0, {acq.acq_number: acq for acq in acqs})
    epoch.analyze()
    epoch.features()
    return epoch


# --- Rheobase and spikes ------------------------------------------------------


@pytest.mark.parametrize(
    ("start_pa", "end_pa", "peak", "expected"),
    [
        (0.0, 300.0, 3000, 150.0),
        (0.0, 300.0, 2000, 75.0),
        (100.0, 300.0, 3000, 200.0),
        (-100.0, 300.0, 3000, 100.0),
    ],
)
def test_rheobase(start_pa, end_pa, peak, expected):
    acq = analyze(ramp_data([peak], start_pa, end_pa))
    assert acq["rheobase_pa"] == pytest.approx(expected, abs=2.5)
    assert acq["ramp_speed_pa/s"] == pytest.approx((end_pa - start_pa) / 0.4)
    assert acq["spike_count"] == 1
    assert np.isnan(acq["mean_rate_hz"])


def test_resampling_does_not_change_the_results():
    raw = analyze(ramp_data([3000, 4000]))
    data = ramp_data([3000, 4000]).add_preprocessor(BSpline(order=2))
    # Analyzed before the trace was ever read, as in ExpManager.
    acq = analyze(data)
    assert data.acquisition.size == 2 * N_SAMPLES
    for key, atol in {
        "rheobase_pa": 0.2,
        "mean_rate_hz": 0.05,
        "resistance_mohm": 0.1,
        "mem_tau_ms": 0.1,
    }.items():
        assert acq[key] == pytest.approx(raw[key], abs=atol)


def test_firing_rate_at_the_middle_of_each_interval():
    acq = analyze(ramp_data([2000, 3000, 3500]))
    rate = acq.firing_rate()
    assert list(rate["interval"]) == [0, 1]
    np.testing.assert_allclose(rate["time_ms"], [250, 325])
    np.testing.assert_allclose(rate["current_pa"], [112.5, 168.75])
    np.testing.assert_allclose(rate["rate_hz"], [10, 20])
    # Two intervals between 200 and 350 ms.
    assert acq["mean_rate_hz"] == pytest.approx(2 / 0.15)


def test_silent_ramp():
    acq = analyze(ramp_data())
    assert acq["spike_count"] == 0
    assert np.isnan(acq["rheobase_pa"])
    assert all(values.size == 0 for values in acq.firing_rate().values())
    current, voltage = acq.iv_curve()
    assert current.size == 4000
    assert (current[0], voltage[0]) == (0, -70)


# --- I-V ----------------------------------------------------------------------


def test_resistance_and_intercept():
    """15 mV over 300 pA is 50 MOhm; the first half of the ramp is fitted."""
    acq = analyze(ramp_data())
    assert acq["resistance_mohm"] == pytest.approx(50)
    assert acq["iv_intercept_mv"] == pytest.approx(-70)
    assert acq["iv_start_pa"] == 0
    assert acq["iv_end_pa"] == pytest.approx(150, abs=0.1)


def test_default_iv_range_ends_halfway_to_the_first_spike():
    acq = analyze(ramp_data([3000]))
    assert acq["iv_end_pa"] == pytest.approx(acq["rheobase_pa"] / 2, abs=0.1)
    assert acq["resistance_mohm"] == pytest.approx(50)


def test_iv_range_in_pa():
    """The slope doubles in the second half of the ramp."""
    trace = ramp_trace()
    trace[3000:5000] += np.linspace(0, 7.5, 2000, endpoint=False)
    data = ramp_data(trace=trace)
    assert analyze(data)["resistance_mohm"] == pytest.approx(50)
    acq = analyze(data, iv_start=160, iv_end=250)
    assert acq["resistance_mohm"] == pytest.approx(100)
    assert (acq["iv_start_pa"], acq["iv_end_pa"]) == pytest.approx((160, 250), abs=0.1)
    # A single limit leaves the other side open.
    assert analyze(data, iv_start=160)["iv_end_pa"] == pytest.approx(300, abs=0.1)
    assert analyze(data, iv_end=100)["iv_start_pa"] == 0


def test_iv_range_stops_at_the_first_spike():
    acq = analyze(ramp_data([3000]), iv_start=50, iv_end=250)
    assert acq["iv_end_pa"] == pytest.approx(acq["rheobase_pa"], abs=0.1)
    outside = analyze(ramp_data([3000]), iv_start=200, iv_end=250)
    assert np.isnan(outside["resistance_mohm"])
    assert np.isnan(outside["iv_end_pa"])


def test_falling_ramp():
    acq = analyze(ramp_data(end_pa=-300, trace=ramp_trace(-15)))
    assert acq["ramp_speed_pa/s"] == pytest.approx(-750)
    assert acq["resistance_mohm"] == pytest.approx(50)
    assert acq["iv_start_pa"] == pytest.approx(-150, abs=0.1)
    assert acq["iv_end_pa"] == 0
    assert acq["mem_tau_ms"] == pytest.approx(10, rel=1e-3)
    assert acq["lag_pa"] == pytest.approx(7.5, rel=1e-3)


# --- Tau and lag --------------------------------------------------------------


@pytest.mark.parametrize("peaks", [[], [3000]])
def test_tau_and_lag(peaks):
    acq = analyze(ramp_data(peaks))
    assert acq["mem_tau_ms"] == pytest.approx(10, rel=1e-3)
    assert acq["mem_tau_r2"] == pytest.approx(1)
    assert acq["lag_pa"] == pytest.approx(750 * 0.01, rel=1e-3)
    x, y = acq.tau_fit_curve()
    assert x[0] == pytest.approx(501)
    np.testing.assert_allclose(
        y, acq.acq_data.acquisition[5010 : 5010 + y.size], atol=0.01
    )


def test_tau_with_noise():
    noise = np.random.default_rng(0).normal(0, 0.3, N_SAMPLES)
    acq = analyze(ramp_data(trace=ramp_trace() + noise))
    assert acq["mem_tau_ms"] == pytest.approx(10, rel=0.1)
    assert 0.9 < acq["mem_tau_r2"] < 1


def assert_no_tau(acq: RampAcquisition):
    assert np.isnan(acq["mem_tau_ms"])
    assert np.isnan(acq["mem_tau_r2"])
    assert np.isnan(acq["lag_pa"])
    assert all(values.size == 0 for values in acq.tau_fit_curve())


def test_no_tau_after_a_rebound_spike():
    acq = analyze(ramp_data([5500]))
    assert acq["rebound_spike"] == 1
    assert acq["spike_count"] == 0
    assert_no_tau(acq)


@pytest.mark.parametrize("samples", [0, 11, 13, 40])
def test_no_tau_without_a_decay_after_the_ramp(samples):
    """40 samples are 3 ms of a 10 ms decay: tau ends at the limit of the fit."""
    data = ramp_data()
    data.array = data.array[: 5000 + samples]
    assert_no_tau(analyze(data))


def test_no_tau_from_a_flat_trace():
    assert_no_tau(analyze(ramp_data(trace=np.full(N_SAMPLES, -70.0))))


def test_tau_window_ends_at_the_next_pulse():
    data = ramp_data()
    data.array[5600:] = -40
    assert analyze(data)["mem_tau_ms"] != pytest.approx(10, rel=0.05)
    data.pulse_segments[2:] = [
        PulseSegment(500.0, 60.0, 0.0),
        PulseSegment(560.0, 440.0, 300.0),
    ]
    assert analyze(data)["mem_tau_ms"] == pytest.approx(10, rel=0.05)


def test_analyzing_again_discards_the_old_results():
    data = ramp_data([5500])
    acq = analyze(data)
    data.array = ramp_trace()
    acq.analyze(None)
    assert acq["rebound_spike"] == 0
    assert np.isnan(acq["rebound_spike_start_index"])
    assert acq["mem_tau_ms"] == pytest.approx(10, rel=1e-3)


# --- Tables -------------------------------------------------------------------


def test_data_formats():
    acq = analyze(ramp_data([3000]))
    values, spikes = acq.data(format_keys=True)
    for key in ("Rheobase (pA)", "Ramp Speed (pA/s)", "Resistance (MOhm)", "Lag (pA)"):
        assert key in values
    assert not {"Freq (Hz)", "Sag (mV)", "Delta V (mV)", "Pulse Amp (pA)"} & set(values)
    assert spikes["Current (pA)"][0] == values["Rheobase (pA)"]
    assert spikes["Peak (ms)"][0] == 300
    assert acq.data("samples")[1]["peak_index"][0] == 3000


def test_epoch_tables():
    epoch = make_epoch(ramp_data([2000, 3000, 3500]), ramp_data(number=2))
    tables = epoch.df_dict
    assert list(tables) == [
        "Spike Parameters",
        "Acq Parameters",
        "Firing Rate",
        "IV Curve",
        "Epoch Parameters",
    ]
    assert tables["Spike Parameters"]["Current (pA)"].is_monotonic_increasing
    assert len(tables["Spike Parameters"]) == 3
    acqs = tables["Acq Parameters"]
    assert acqs["Spike Count"].tolist() == [3, 0]
    assert acqs["Peak (ms)"].iloc[0] == 200
    assert not [column for column in acqs if column.endswith(("_x", "_y"))]
    np.testing.assert_allclose(tables["Firing Rate"]["Rate (Hz)"], [10, 20])
    # 1 ms bins; the silent ramp is used completely.
    curve = tables["IV Curve"]
    assert (curve["Acq Number"] == 2).sum() == 400
    silent = curve[curve["Acq Number"] == 2]
    slope = np.polyfit(silent["Current (pA)"], silent["Voltage (mV)"], 1)[0]
    assert slope * 1000 == pytest.approx(50)


def test_epoch_averages_the_first_spiking_ramp_of_each_cycle():
    silent = ramp_data(number=1, end_pa=100)
    first = ramp_data([2000], number=2)
    later = ramp_data([1500], start_pa=200, end_pa=500, number=3)
    second_cycle = ramp_data([3000], number=4)
    second_cycle.cycle = 1
    row = make_epoch(silent, first, later, second_cycle).df_dict["Epoch Parameters"]
    assert len(row) == 1
    row = row.iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(112.5, abs=2.5)
    assert row["Ramp Speed (pA/s)"] == pytest.approx(750)
    assert row["Lag (pA)"] == pytest.approx(7.5, rel=1e-2)
    assert (row["Acquisitions"], row["Spiking Acquisitions"]) == (4, 3)


def test_epoch_without_spikes():
    epoch = make_epoch(ramp_data(), ramp_data(number=2))
    row = epoch.df_dict["Epoch Parameters"].iloc[0]
    assert np.isnan(row["Rheobase (pA)"])
    assert row["Resistance (MOhm)"] == pytest.approx(50)
    assert row["Mem Tau (ms)"] == pytest.approx(10, rel=1e-3)
    assert row["Spiking Acquisitions"] == 0
    assert epoch.df_dict["Spike Parameters"].empty
    assert epoch.df_dict["Firing Rate"].empty


def test_epoch_skips_steps():
    epoch = make_epoch(*make_epoch_acqs(0, 1).values())
    assert list(epoch._acquisitions) == [4]
    steps = list(make_epoch_acqs(0, 1).values())[:3]
    assert make_epoch(*steps).df_dict == {}


def test_abf_ramps():
    """Six ramps that start at 0 to 500 pA.

    The 700 pA sweep fires a fused burst that used to crash the analysis.
    """
    epochs = ABFLoader(callback_func=lambda x: None).load_files([RAMP_ABF])
    ((_, acqs),) = epochs.items()
    tables = make_epoch(*acqs.values()).df_dict
    table = tables["Acq Parameters"]
    assert table["Spike Count"].tolist() == [0, 9, 18, 21, 23, 24]
    np.testing.assert_allclose(
        table["Rheobase (pA)"],
        [np.nan, 136.732, 204.242, 306.0, 403.888, 502.1],
        atol=0.05,
    )
    # A rebound spike follows the second ramp.
    assert table["Rebound Spike"].tolist() == [0, 1, 0, 0, 0, 0]
    assert table["Rebound Spike Start (ms)"].iloc[1] == pytest.approx(1050.4)
    assert table["Mem Tau (ms)"].isna().tolist() == [False, True] + [False] * 4
    assert table["Mem Tau (ms)"].iloc[0] == pytest.approx(21.7, abs=0.5)
    assert table["Mem Tau (ms)"].iloc[2:].between(7, 9.5).all()
    row = tables["Epoch Parameters"].iloc[0]
    assert row["Rheobase (pA)"] == pytest.approx(136.732)
    assert row["Threshold (ms)"] == pytest.approx(356.1)
