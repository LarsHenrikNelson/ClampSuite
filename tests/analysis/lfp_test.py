"""LFP analysis class tests (C14), on synthetic responses at 10 kHz.

The measurements are tested in ``tests/functions/lfp_test.py``; these tests cover the
pulses, the tables and ``ExpManager``.
"""

import numpy as np
import pytest

from clampsuite.analysis.lfp.acq import LFPAcquisition, LFPAcquisitionConfig
from clampsuite.analysis.lfp.epoch import LFPConfig, LFPEpoch
from clampsuite.loader.acquisition_data import (
    AcquisitionData,
    DigitalPulse,
    build_pulse_segments,
)
from clampsuite.manager import ExpManager
from clampsuite.preprocess.resample import Decimate
from tests.functions.lfp_test import lfp


def make_acq(fields, number=1, volley=0.02, isi=50.0, pulse_amp=5.0):
    """Field potentials of the given sizes, one per pulse from 100 ms on."""
    pulses = [(100 + i * isi, volley, field) for i, field in enumerate(fields)]
    return AcquisitionData(
        acq_number=number,
        array=lfp(pulses, size_ms=400),
        epoch=1,
        name=f"AD1_{number}",
        pulse_pattern=0,
        rc_amp=0,
        rc_check_pulse_end_index=0,
        rc_check_pulse_start_index=0,
        _fs=10000,
        time_stamp=0,
        pulse_segments=build_pulse_segments(
            pulse_amp, 100, 1, len(fields), isi, 400, False
        ),
    )


def analyzed(acq, **settings) -> LFPAcquisition:
    analysis = LFPAcquisition(acq)
    analysis.analyze(LFPAcquisitionConfig(**settings))
    return analysis


def make_epoch(acqs) -> LFPEpoch:
    epoch = LFPEpoch(LFPConfig())
    epoch.load_acquisitions(1, {acq.acq_number: acq for acq in acqs})
    epoch.analyze()
    epoch.features()
    return epoch


def test_data():
    analysis = LFPAcquisition(make_acq([0.06, 0.03]))
    analysis.analyze()
    acq_data, pulse_data = analysis.data()
    assert pulse_data["pulse_start_ms"] == pytest.approx([100, 150])
    assert pulse_data["time_after_first_pulse_ms"] == pytest.approx([0, 50])
    assert pulse_data["fiber_volley_mv"] == pytest.approx([-0.02, -0.02])
    assert pulse_data["fiber_volley_peak_ms"] == pytest.approx([102.5, 152.5])
    assert pulse_data["fiber_volley_time_to_peak_ms"] == pytest.approx([2.5, 2.5])
    assert pulse_data["field_potential_mv"] == pytest.approx([-0.06, -0.03])
    assert pulse_data["field_potential_ratio"] == pytest.approx([1, 0.5])
    assert pulse_data["field_potential_peak_ms"] == pytest.approx([111, 161])
    assert pulse_data["field_potential_time_to_peak_ms"] == pytest.approx([11, 11])
    assert pulse_data["slope_mv/ms"] == pytest.approx([-0.01, -0.005])
    assert pulse_data["slope_ratio"] == pytest.approx([1, 0.5])
    assert pulse_data["slope_per_fiber_volley"] == pytest.approx([0.5, 0.25])
    assert acq_data["baseline_mv"] == pytest.approx(0.3)
    assert acq_data["noise_sd_mv"] == pytest.approx(0, abs=1e-9)
    assert acq_data["pulses"] == 2
    assert acq_data["field_potentials_found"] == acq_data["fiber_volleys_found"] == 2
    assert acq_data["paired_pulse_ratio"] == pytest.approx(0.5)
    assert acq_data["slope_paired_pulse_ratio"] == pytest.approx(0.5)


def test_responses_that_are_not_found_are_nan():
    acq_data, pulse_data = analyzed(make_acq([0, 0.06])).data()
    assert list(pulse_data["field_potential_found"]) == [False, True]
    assert np.isnan(pulse_data["field_potential_peak_ms"][0])
    assert np.isnan(pulse_data["field_potential_ratio"]).all()
    assert acq_data["field_potentials_found"] == 1
    assert np.isnan(acq_data["paired_pulse_ratio"])


def test_pulses_come_from_the_config_then_digital_then_command():
    acq = make_acq([0.06, 0.03], pulse_amp=0)
    with pytest.raises(ValueError, match="Acquisition 1: no stimulation pulses"):
        analyzed(acq)
    assert len(analyzed(acq, pulse_starts=(100,)).responses()) == 1
    acq.digital_pulses = [DigitalPulse(100, 1, 0), DigitalPulse(150, 1, 0)]
    assert [r.pulse_index for r in analyzed(acq).responses()] == [1000, 1500]


def test_results_before_analysis_raise():
    with pytest.raises(ValueError, match="Run analysis first"):
        LFPAcquisition(make_acq([0.06])).data()


def test_resampled_acquisition_gives_the_same_results():
    acq = make_acq([0.06, 0.03])
    _, expected = analyzed(acq).data()
    acq.add_preprocessor(Decimate(q=2))
    _, pulse_data = analyzed(acq).data()
    assert acq.fs == 5000
    for key in ("fiber_volley_peak_ms", "field_potential_peak_ms"):
        assert pulse_data[key] == pytest.approx(expected[key], abs=0.4)
    assert pulse_data["slope_mv/ms"] == pytest.approx(expected["slope_mv/ms"], 0.03)


def test_samples_output_renames_the_times():
    _, samples = analyzed(make_acq([0.06])).data(output_type="samples")
    assert samples["field_potential_peak_samples"] == pytest.approx([1110])
    assert "field_potential_peak_ms" not in samples
    assert samples["slope_mv/ms"] == pytest.approx([-0.01])


def test_plot_data_lies_on_the_trace():
    analysis = analyzed(make_acq([0.06, 0, 0.03]))
    x, trace = analysis.acquisition()
    points = (
        analysis.fiber_volleys(),
        analysis.field_potentials(),
        analysis.slope_starts(),
    )
    for plot in points:
        assert plot[0].size == 2
    fits = analysis.slope_fits()
    assert len(fits) == 2
    for plot in (*points, *fits):
        assert plot[1] == pytest.approx(np.interp(plot[0], x, trace))


def test_volley_measured_as_a_mean_is_marked():
    analysis = analyzed(make_acq([0.06], volley=0))
    _, pulse_data = analysis.data()
    assert list(pulse_data["fiber_volley_is_mean"]) == [True]
    _, height = analysis.fiber_volleys()
    assert height - 0.3 == pytest.approx(pulse_data["fiber_volley_mv"])


def test_epoch_tables():
    acqs = [
        make_acq([0.06, 0.03], number=1),
        make_acq([0.12, 0], number=2, volley=0.04),
        make_acq([0.06, 0.06], number=3, volley=-0.02),  # Positive: not a volley.
        make_acq([0.06, 0.06], number=4, isi=100),
    ]
    tables = make_epoch(acqs).df_dict
    assert len(tables["Pulse Parameters"]) == 8
    assert list(tables["Acq Parameters"]["Acq Number"]) == [1, 2, 3, 4]

    epoch = tables["Epoch Parameters"]
    # Acquisition 4 has other pulse times.
    assert epoch["Acquisitions"].tolist() == [3, 3, 1, 1]
    assert epoch["Time After First Pulse (ms)"].tolist() == [0, 50, 0, 100]
    assert epoch["Field Potential Found"].tolist() == pytest.approx([1, 2 / 3, 1, 1])
    assert epoch["Fiber Volley Found"].tolist() == pytest.approx([2 / 3, 1 / 3, 1, 1])
    assert epoch["Field Potential (mV)"].tolist() == pytest.approx(
        [-0.08, -0.045, -0.06, -0.06]
    )
    assert epoch["Field Potential Ratio"].tolist() == pytest.approx([1, 0.5625, 1, 1])
    # Only the acquisitions with a fiber volley: (0.01 + 0.02) / (0.02 + 0.04).
    assert epoch["Slope Per Fiber Volley"].iloc[0] == pytest.approx(0.5)


def test_empty_epoch_has_no_tables():
    assert make_epoch([]).df_dict == {}


def test_exp_manager_runs_the_analysis():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {1: {i: make_acq([0.06, 0.03], number=i) for i in (1, 2)}}
    exp.add_analyses([LFPConfig()])
    assert exp.analyze()
    exp.reject(2)
    tables = exp.get_all_data()["lfp"][1]
    assert set(tables["Pulse Parameters"]["Acq Number"]) == {1}
