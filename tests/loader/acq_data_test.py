import dataclasses

import numpy as np
import pytest

from clampsuite.loader import AcquisitionData, PulseSegment


def make_acq(
    segments: list[PulseSegment] | None = None,
    fs: float = 10000.0,
    size: int = 10000,
    multiplier: float = 1.0,
) -> AcquisitionData:
    if segments is None:
        segments = [
            PulseSegment(0.0, 100.0, 0.0),
            PulseSegment(100.0, 1.0, -50.0),
            PulseSegment(101.0, 899.0, 0.0),
        ]
    acq = AcquisitionData(
        acq_number=1,
        array=np.zeros(size),
        epoch=0,
        name="test",
        pulse_pattern=0,
        rc_amp=0.0,
        rc_check_pulse_end_index=size,
        rc_check_pulse_start_index=size,
        _fs=fs,
        time_stamp=0.0,
        pulse_segments=segments,
    )
    acq._fs_multiplier = multiplier
    return acq


def test_pulse_segment():
    segment = PulseSegment(100.0, 1.0, -50.0)
    assert segment.start == 100.0
    assert segment.duration == 1.0
    assert segment.end == 101.0
    assert segment.amp == -50.0
    assert segment.seg_type == "step"


def test_pulse_segment_frozen():
    segment = PulseSegment(100.0, 1.0, -50.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        segment.amp = 0.0  # ty: ignore[invalid-assignment]


def test_compat_properties():
    acq = make_acq()
    assert acq.pulse_amp == -50.0
    assert acq.amp_start == 0.0
    assert acq.pulse_start_index == 1000
    assert acq.pulse_end_index == 1010


def test_pulse_indices():
    acq = make_acq()
    assert acq.pulse_indices(1) == (1000, 1010)
    assert acq.pulse_indices(0) == (0, 1000)
    assert acq.pulse_indices(2) == (1010, 10000)
    with pytest.raises(IndexError):
        acq.pulse_indices(3)


def test_num_pulses():
    baseline = PulseSegment(0.0, 1000.0, 0.0)
    pulse = PulseSegment(1000.0, 1.0, 5.0)
    gap = PulseSegment(1001.0, 99.0, 0.0)
    pulse2 = PulseSegment(1100.0, 1.0, 5.0)
    tail = PulseSegment(1101.0, 2899.0, 0.0)
    assert make_acq().num_pulses == 1
    assert make_acq([baseline, pulse, gap, pulse2, tail]).num_pulses == 2
    assert make_acq([PulseSegment(0.0, 10000.0, 0.0)]).num_pulses == 0


def test_single_segment_fallbacks():
    acq = make_acq([PulseSegment(0.0, 1000.0, 0.0)])
    assert acq.pulse_amp == 0.0
    assert acq.amp_start == 0.0
    assert acq.pulse_start_index == 0
    assert acq.pulse_end_index == 10000
    assert acq.num_pulses == 0


def test_resampled_indices():
    acq = make_acq(multiplier=0.5)
    assert acq.fs == 5000.0
    assert acq.pulse_start_index == 500
    assert acq.pulse_end_index == 505
    assert acq.pulse_indices(1) == (500, 505)


def test_resampled_end_index_fallback():
    acq = make_acq([PulseSegment(0.0, 1000.0, 0.0)], multiplier=0.5)
    assert acq.pulse_end_index == 5000
