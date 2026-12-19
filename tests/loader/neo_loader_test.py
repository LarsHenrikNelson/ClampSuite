from pathlib import Path

import pytest

from clampsuite.loader import ABFLoader

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "abf"

ABF_FILES = [
    DATA_DIR / "2026_04_08_0002.abf",
    DATA_DIR / "2026_04_08_0003.abf",
]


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
