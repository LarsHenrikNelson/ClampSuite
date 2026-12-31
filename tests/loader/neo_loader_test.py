from pathlib import Path

import numpy as np
import pytest

from clampsuite.loader import ABFLoader, DigitalPulse
from clampsuite.loader.neo_loader import read_digital_pulses

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "abf"

ABF_FILES = [
    DATA_DIR / "2026_04_08_0002.abf",
    DATA_DIR / "2026_04_08_0003.abf",
]

STIMULUS_FILE = DATA_DIR / "2026_12_31_0001.abf"


def loader() -> ABFLoader:
    return ABFLoader(callback_func=lambda x: None)


def load_acqs(path: Path) -> dict:
    epochs = loader().load_files([path])
    return next(iter(epochs.values()))


def test_abf_step_increments():
    acqs = load_acqs(ABF_FILES[0])
    acq1, acq2 = acqs[min(acqs)], acqs[min(acqs) + 1]
    baseline, pulse, tail = acq1.pulse_segments
    assert (baseline.start, baseline.duration, baseline.amp) == (0.0, 500.0, 0.0)
    assert (pulse.start, pulse.duration, pulse.amp) == (500.0, 1000.0, -150.0)
    assert pulse.seg_type == "step"
    assert acq1.acq_type == "step"
    assert acq1.num_pulses == 1
    assert acq1.pulse_indices(1) == (5000, 15000)
    assert acq1.pulse_amp == -150.0
    assert acq2.pulse_segments[1].amp == -125.0
    assert acq2.pulse_amp == -125.0


def test_abf_ramp_and_baseline_increments():
    acqs = load_acqs(ABF_FILES[1])
    numbers = sorted(acqs)
    acq1, acq2 = acqs[numbers[0]], acqs[numbers[1]]
    baseline, pulse, tail = acq1.pulse_segments
    assert (baseline.start, baseline.duration, baseline.amp) == (0.0, 50.0, 0.0)
    assert (pulse.start, pulse.duration, pulse.amp) == (50.0, 1000.0, 100.0)
    assert pulse.seg_type == "ramp"
    assert acq1.acq_type == "ramp"
    assert acq1.pulse_indices(1) == (500, 10500)
    assert acq2.pulse_segments[0].amp == 100.0
    assert acq2.pulse_segments[1].amp == 220.0
    assert acq2.amp_start == 100.0
    assert acq2.pulse_amp == 220.0


def test_abf_segments_contiguous():
    for path in ABF_FILES:
        for acq in load_acqs(path).values():
            segments = acq.pulse_segments
            assert len(segments) >= 2
            assert segments[0].start == 0.0
            for left, right in zip(segments, segments[1:]):
                assert left.end == pytest.approx(right.start)
                assert left.duration >= 0


# --- Stimulus files ---------------------------------------------------------


def test_stimulus_file_has_no_pulse_from_the_epoch_table():
    # The header still has a -150 pA step that was not played (BUG-67).
    (acq,) = load_acqs(STIMULUS_FILE).values()
    (segment,) = acq.pulse_segments
    assert (segment.start, segment.duration, segment.amp) == (0.0, 8000.0, 0.0)
    assert acq.acq_type == "other"


def test_stimulus_file_is_aligned_with_the_recording():
    """Sample k of the .atf is sample k of the loaded sweep (recorded one later)."""
    abf = loader()
    abf.main_channel = 1  # the recorded current
    epochs = abf.load_files([STIMULUS_FILE])
    (acq,) = next(iter(epochs.values())).values()
    current = acq.acquisition
    assert current.size == 80000
    negative = np.flatnonzero(current < -25)
    assert (negative[0], negative[-1] + 1) == (30001, 35001)
    # +50 pA in samples 0-2000 and 62000-64000: the first and last 1/64 of the sweep
    # are at the holding level, and the last value stays on after the end of the file.
    positive = np.flatnonzero(current > 25)
    (gap,) = np.flatnonzero(np.diff(positive) > 1).tolist()
    assert (positive[0], positive[gap] + 1) == (1251, 2001)
    assert (positive[gap + 1], positive[-1] + 1) == (62001, 78751)


def test_sweeps_count_from_zero_in_every_file():
    acqs = next(iter(loader().load_files(ABF_FILES).values()))
    assert sorted(acqs) == list(range(1, len(acqs) + 1))
    for cycle in (1, 2):
        sweeps = [acq for acq in acqs.values() if acq.cycle == cycle]
        assert [acq.sweep for acq in sweeps] == list(range(len(sweeps)))
        assert {acq.n_sweeps for acq in sweeps} == {len(sweeps)}


# --- Digital outputs --------------------------------------------------------


def header(epochs, dac=1, **protocol) -> dict:
    """Header with one ``(samples, digital value, extra fields)`` per epoch."""
    table, patterns = {}, []
    for number, (samples, value, extra) in enumerate(epochs):
        fields = {
            "nEpochNum": number,
            "lEpochInitDuration": samples,
            "lEpochDurationInc": 0,
            "lEpochPulsePeriod": 0,
            "lEpochPulseWidth": 0,
            "nDigitalValue": value,
            "nDigitalTrainValue": 0,
            "nAlternateDigitalValue": 0,
            "nAlternateDigitalTrainValue": 0,
            **extra,
        }
        table[number] = fields
        patterns.append(fields)
    return {
        "protocol": {"nDigitalEnable": 1, "nActiveDACChannel": dac, **protocol},
        "dictEpochInfoPerDAC": {dac: table},
        "EpochInfo": patterns,
    }


# Two 1 ms pulses, 51 ms apart: the header of a real paired-pulse recording.
PAIRED = [(50, 0, {}), (10, 1, {}), (500, 0, {}), (10, 1, {})]


def test_digital_paired_pulse():
    pulses = read_digital_pulses(header(PAIRED), 0, 10000.0)
    assert pulses == [DigitalPulse(5.0, 1.0, 0), DigitalPulse(56.0, 1.0, 0)]
    assert pulses[1].end == 57.0


def test_disabled_digital_outputs_have_no_pulses():
    assert read_digital_pulses(header(PAIRED, nDigitalEnable=0), 0, 10000.0) == []
    # These files have a pattern (15) for the first epoch, but no digital output.
    for path in ABF_FILES:
        assert all(not acq.digital_pulses for acq in load_acqs(path).values())


def test_digital_output_over_consecutive_epochs_is_one_pulse():
    pulses = read_digital_pulses(
        header([(50, 0, {}), (10, 1, {}), (20, 5, {})]), 0, 1e4
    )
    assert pulses == [DigitalPulse(5.0, 3.0, 0), DigitalPulse(6.0, 2.0, 2)]


def test_digital_train():
    train = {
        "nDigitalTrainValue": 2,
        "lEpochPulsePeriod": 200,
        "lEpochPulseWidth": 10,
    }
    pulses = read_digital_pulses(header([(50, 0, {}), (600, 0, train)]), 0, 1e4)
    assert [p.start for p in pulses] == [5.0, 25.0, 45.0]
    assert {(p.duration, p.channel) for p in pulses} == {(1.0, 1)}


def test_digital_pulses_follow_the_sweep():
    longer = [(50, 0, {"lEpochDurationInc": 100}), (10, 1, {})]
    pulses = read_digital_pulses(header(longer), 2, 1e4)
    assert pulses == [DigitalPulse(25.0, 1.0, 0)]

    alternate = [(50, 0, {"nAlternateDigitalValue": 1}), (10, 1, {})]
    info = header(alternate, nAlternateDigitalOutputState=1)
    assert read_digital_pulses(info, 0, 1e4) == [DigitalPulse(5.0, 1.0, 0)]
    assert read_digital_pulses(info, 1, 1e4) == [DigitalPulse(0.0, 5.0, 0)]
