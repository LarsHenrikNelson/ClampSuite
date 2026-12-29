import dataclasses

import numpy as np
import pytest

from clampsuite.loader import AcquisitionData, PulseSegment
from clampsuite.preprocess.base import Preprocessor
from clampsuite.preprocess.resample import BSpline, Decimate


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


# ---------------------------------------------------------------------------
# Cached trace (C8l) and sampling rate during preprocessing (BUG-55)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CountingScale(Preprocessor):
    """Multiplies the trace and records the sampling rate of every call."""

    factor: float = 2.0
    calls: list[float] = dataclasses.field(default_factory=list, repr=False)

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        self.calls.append(fs)
        return array * self.factor


def noisy_acq(size: int = 4000) -> AcquisitionData:
    acq = make_acq(size=size)
    acq.array = np.random.default_rng(0).normal(0, 1, size)
    return acq


def test_trace_is_computed_once():
    scale = CountingScale()
    acq = noisy_acq().add_preprocessor(scale)
    first = acq.acquisition
    assert acq.acquisition is first
    assert len(scale.calls) == 1


def test_trace_is_read_only():
    acq = noisy_acq()
    with pytest.raises(ValueError, match="read-only"):
        acq.acquisition[0] = 1.0
    assert acq.array.flags.writeable


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda acq: setattr(acq, "gain", 3.0), lambda y: y * 6.0),
        (lambda acq: setattr(acq, "offset", 1.0), lambda y: (y + 1.0) * 2.0),
        (lambda acq: setattr(acq, "array", acq.array + 1), lambda y: (y + 1) * 2.0),
        (
            lambda acq: setattr(acq, "rc_check_pulse_start_index", 100),
            lambda y: y[:100] * 2.0,
        ),
        (lambda acq: acq.add_preprocessor(CountingScale(5.0)), lambda y: y * 10.0),
        (lambda acq: acq.clear_preprocessors(), lambda y: y),
        (
            lambda acq: setattr(acq._preprocessors[0], "factor", 4.0),
            lambda y: y * 4.0,
        ),
    ],
    ids=["gain", "offset", "array", "rc", "add", "clear", "preprocessor setting"],
)
def test_trace_follows_every_change(change, expected):
    acq = noisy_acq().add_preprocessor(CountingScale())
    raw = acq.array.copy()
    _ = acq.acquisition
    change(acq)
    np.testing.assert_allclose(acq.acquisition, expected(raw))


def test_clear_cache_after_an_in_place_change():
    acq = noisy_acq()
    _ = acq.acquisition
    acq.array[0] = 50.0
    acq.clear_cache()
    assert acq.acquisition[0] == 50.0


def test_filter_before_resample_reads_the_same_every_time():
    """BUG-55: later reads gave the filter the resampled rate."""
    scale = CountingScale()
    acq = noisy_acq().add_preprocessor([scale, BSpline(order=4)])
    first = acq.acquisition
    acq.clear_cache()
    np.testing.assert_array_equal(acq.acquisition, first)
    acq.get_baseline()
    assert scale.calls == [10000.0] * 3


def test_two_resamplers_combine():
    scale = CountingScale()
    acq = noisy_acq().add_preprocessor([BSpline(order=4), Decimate(q=2), scale])
    assert acq.acquisition.size == 8000
    assert acq.fs == pytest.approx(20000.0)
    assert scale.calls == [20000.0]


def test_clear_preprocessors_restores_the_sampling_rate():
    acq = noisy_acq().add_preprocessor(BSpline(order=4))
    _ = acq.acquisition
    acq.clear_preprocessors()
    assert acq.fs == 10000.0
