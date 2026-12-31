"""Evoked PSC analysis class tests (C13), on synthetic trains at 10 kHz.

The measurements are tested in ``tests/functions/evoked_psc_test.py``; these tests
cover the pulses, the tables and ``ExpManager``.
"""

import numpy as np
import pytest

from clampsuite.analysis.evoked.acq import (
    EvokedPSCAcquisition,
    EvokedPSCAcquisitionConfig,
)
from clampsuite.analysis.evoked.epoch import EvokedPSCConfig, EvokedPSCEpoch
from clampsuite.loader.acquisition_data import (
    AcquisitionData,
    DigitalPulse,
    build_pulse_segments,
)
from clampsuite.manager import ExpManager
from clampsuite.preprocess.resample import Decimate

FS = 10000


def make_acq(
    amplitudes, number=1, isi=50.0, sign=-1, noise=1.0, pulse_amp=5.0
) -> AcquisitionData:
    x = np.arange(10000) / 10
    trace = np.random.default_rng(number).normal(-40, noise, x.size)
    for index, amplitude in enumerate(amplitudes):
        t = np.clip(x - (200 + index * isi + 4), 0, None)
        y = (1 - np.exp(-t)) * np.exp(-t / 15)
        trace += sign * amplitude * y / np.max(y)
    return AcquisitionData(
        acq_number=number,
        array=trace,
        epoch=1,
        name=f"AD0_{number}",
        pulse_pattern=0,
        rc_amp=0,
        rc_check_pulse_end_index=0,
        rc_check_pulse_start_index=0,
        _fs=FS,
        time_stamp=0,
        pulse_segments=build_pulse_segments(
            pulse_amp, 200, 1, len(amplitudes), isi, 1000, False
        ),
        units="pA",
    )


def analyzed(acq, **settings) -> EvokedPSCAcquisition:
    analysis = EvokedPSCAcquisition(acq)
    analysis.analyze(EvokedPSCAcquisitionConfig(**settings))
    return analysis


def make_epoch(acqs, **settings) -> EvokedPSCEpoch:
    config = EvokedPSCConfig(acquisition_config=EvokedPSCAcquisitionConfig(**settings))
    epoch = EvokedPSCEpoch(config)
    epoch.load_acquisitions(1, {acq.acq_number: acq for acq in acqs})
    epoch.analyze()
    epoch.features()
    return epoch


def test_pulses_come_from_the_acquisition():
    analysis = EvokedPSCAcquisition(make_acq([200, 100, 50]))
    analysis.analyze()
    acq_data, pulse_data = analysis.data()
    assert pulse_data["pulse_start_ms"] == pytest.approx([200, 250, 300])
    assert pulse_data["time_after_first_pulse_ms"] == pytest.approx([0, 50, 100])
    assert pulse_data["amplitude_pa"] == pytest.approx([200, 100, 50], abs=5)
    assert acq_data["paired_pulse_ratio"] == pytest.approx(0.5, abs=0.03)
    assert acq_data["pulses"] == 3
    assert acq_data["failures"] == 0
    assert acq_data["direction"] == "negative"
    assert acq_data["baseline_pa"] == pytest.approx(-40, abs=0.5)
    assert len(analysis.responses()) == 3


def test_given_pulse_starts_replace_those_of_the_acquisition():
    acq = make_acq([200, 100], pulse_amp=0)
    with pytest.raises(ValueError, match="Acquisition 1: no stimulation pulses"):
        analyzed(acq)
    _, pulse_data = analyzed(acq, pulse_starts=(200, 250)).data()
    assert pulse_data["amplitude_pa"] == pytest.approx([200, 100], abs=5)


def test_digital_pulses_are_used_before_the_command():
    acq = make_acq([200, 100], pulse_amp=0)
    acq.digital_pulses = [DigitalPulse(200, 1, 0), DigitalPulse(250, 1, 0)]
    # A command step, e.g. an access resistance check, is not a stimulus.
    acq.pulse_segments = build_pulse_segments(-5, 700, 50, 1, 0, 1000, False)
    _, pulse_data = analyzed(acq).data()
    assert pulse_data["pulse_start_ms"] == pytest.approx([200, 250])
    assert pulse_data["amplitude_pa"] == pytest.approx([200, 100], abs=5)

    acq.digital_pulses.append(DigitalPulse(10, 1, 3))
    with pytest.raises(ValueError, match=r"digital outputs \[0, 3\] all have pulses"):
        analyzed(acq)
    _, pulse_data = analyzed(acq, digital_channel=0).data()
    assert pulse_data["pulse_start_ms"] == pytest.approx([200, 250])
    with pytest.raises(ValueError, match="digital output 2 has no pulses"):
        analyzed(acq, digital_channel=2)


def test_errors_name_the_acquisition_and_keep_the_last_results():
    analysis = analyzed(make_acq([200], number=7))
    before = analysis.responses()
    with pytest.raises(ValueError, match="Acquisition 7: Pulses must start inside"):
        analysis.analyze(EvokedPSCAcquisitionConfig(pulse_starts=(5000,)))
    assert analysis.responses() == before


def test_results_before_analysis_raise():
    with pytest.raises(ValueError, match="Run analysis first"):
        EvokedPSCAcquisition(make_acq([200])).data()


def test_resampled_acquisition_gives_the_same_times():
    acq = make_acq([200, 100], noise=0.1)
    _, expected = analyzed(acq).data()
    acq.add_preprocessor(Decimate(q=2))
    _, pulse_data = analyzed(acq).data()
    assert acq.fs == FS / 2
    for key in ("pulse_start_ms", "peak_ms", "latency_ms", "decay_tau_ms"):
        assert pulse_data[key] == pytest.approx(expected[key], abs=0.6)
    assert pulse_data["amplitude_pa"] == pytest.approx(expected["amplitude_pa"], 2e-2)


def test_samples_output_renames_the_times():
    analysis = analyzed(make_acq([200, 100]))
    _, ms = analysis.data()
    _, samples = analysis.data(output_type="samples")
    assert samples["peak_samples"] == pytest.approx(ms["peak_ms"] * 10)
    assert "peak_ms" not in samples
    assert samples["amplitude_pa"] == pytest.approx(ms["amplitude_pa"])
    assert samples["rise_rate_pa/ms"] == pytest.approx(ms["rise_rate_pa/ms"])


def test_ratio_to_a_failure_is_nan():
    acq_data, pulse_data = analyzed(make_acq([0, 100]), direction="negative").data()
    assert list(pulse_data["failure"]) == [True, False]
    assert acq_data["failures"] == 1
    assert np.isnan(acq_data["paired_pulse_ratio"])


@pytest.mark.parametrize("sign", [-1, 1])
def test_plot_data_lies_on_the_trace(sign):
    analysis = analyzed(make_acq([200, 100], sign=sign, noise=0.1))
    x, trace = analysis.acquisition()
    for plot in (analysis.peaks(), *analysis.decay_fits()):
        assert plot[1] == pytest.approx(np.interp(plot[0], x, trace), abs=2)
    tail_x, tail = analysis.tail()
    assert tail_x.size == tail.size == trace.size
    # Up to the response the tail follows the trace.
    before_second = (tail_x >= 250.5) & (tail_x < 253.5)
    assert tail[before_second] == pytest.approx(trace[before_second], abs=2)
    onset_x, onset_y = analysis.onsets()
    assert onset_x == pytest.approx([204, 254], abs=0.6)
    assert onset_y == pytest.approx(np.interp(onset_x, tail_x, tail))


def test_epoch_tables():
    amplitudes = [[200, 100], [100, 80], [300, 0]]
    acqs = [make_acq(a, number=i) for i, a in enumerate(amplitudes, 1)]
    tables = make_epoch(acqs).df_dict
    assert len(tables["Pulse Parameters"]) == 6
    assert list(tables["Acq Parameters"]["Acq Number"]) == [1, 2, 3]

    epoch = tables["Epoch Parameters"].set_index("Pulse")
    assert list(epoch["Acquisitions"]) == [3, 3]
    assert epoch["Amplitude (pA)"].tolist() == pytest.approx([200, 60], abs=4)
    # The ratio of the means, not the mean of 0.5, 0.8 and 0.
    assert epoch["Amplitude Ratio"].tolist() == pytest.approx([1, 0.3], abs=0.02)
    assert epoch["Failure Rate"].tolist() == pytest.approx([0, 1 / 3])
    assert epoch["Latency (ms)"].tolist() == pytest.approx([4, 4], abs=0.6)
    assert (epoch["Latency SD (ms)"] < 0.5).all()
    assert "Charge (fC)" in epoch


def test_epoch_keeps_directions_and_pulse_times_apart():
    acqs = [
        make_acq([200, 100], number=1),
        make_acq([200, 100], number=2, sign=1),
        make_acq([200, 150], number=3, isi=100),
        make_acq([200, 100], number=4),
    ]
    epoch = make_epoch(acqs).df_dict["Epoch Parameters"]
    columns = ["Direction", "Acquisitions", "Pulse", "Time After First Pulse (ms)"]
    assert epoch[columns].to_numpy().tolist() == [
        ["negative", 2, 1, 0],
        ["negative", 2, 2, 50],
        ["positive", 1, 1, 0],
        ["positive", 1, 2, 50],
        ["negative", 1, 1, 0],
        ["negative", 1, 2, 100],
    ]
    assert epoch["Amplitude Ratio"].iloc[[1, 5]].tolist() == pytest.approx(
        [0.5, 0.75], abs=0.03
    )


def test_epoch_ratio_without_any_first_response_is_nan():
    acqs = [make_acq([0, 100], number=i) for i in (1, 2)]
    epoch = make_epoch(acqs, direction="negative").df_dict["Epoch Parameters"]
    assert epoch["Failure Rate"].tolist() == [1, 0]
    assert epoch["Amplitude Ratio"].isna().all()


def test_empty_epoch_has_no_tables():
    assert make_epoch([]).df_dict == {}


def test_exp_manager_runs_the_analysis():
    exp = ExpManager()
    exp.set_callback(lambda message: None)
    exp.epochs = {1: {i: make_acq([200, 100], number=i) for i in (1, 2)}}
    exp.add_analyses([EvokedPSCConfig()])
    assert exp.analyze()
    exp.reject(2)
    tables = exp.get_all_data()["evoked_psc"][1]
    assert set(tables["Pulse Parameters"]["Acq Number"]) == {1}
    exp.analyze_acquisition(
        "evoked_psc", 1, EvokedPSCAcquisitionConfig(curve_fit_decay=2)
    )
    exp.restore(2)
    pulses = exp.get_all_data()["evoked_psc"][1]["Pulse Parameters"]
    fast = pulses.set_index("Acq Number")["Decay Tau Fast (ms)"]
    assert fast.loc[1].notna().all()
    assert fast.loc[2].isna().all()
