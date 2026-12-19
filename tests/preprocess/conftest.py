import numpy as np
import pytest

from clampsuite.loader import AcquisitionData, PulseSegment


@pytest.fixture
def make_acq():
    """Factory for offline ``AcquisitionData`` fixtures (no loader needed)."""

    def _make_acq(
        segments: list[PulseSegment] | None = None,
        fs: float = 10000.0,
        size: int = 10000,
        multiplier: float = 1.0,
        gain: float = 1.0,
        array: np.ndarray | None = None,
    ) -> AcquisitionData:
        if segments is None:
            segments = [
                PulseSegment(0.0, 100.0, 0.0),
                PulseSegment(100.0, 1.0, -50.0),
                PulseSegment(101.0, 899.0, 0.0),
            ]
        if array is None:
            array = np.zeros(size)
        acq = AcquisitionData(
            acq_number=1,
            array=array,
            epoch=0,
            name="test",
            pulse_pattern=0,
            rc_amp=0.0,
            rc_check_pulse_end_index=size,
            rc_check_pulse_start_index=size,
            _fs=fs,
            time_stamp=0.0,
            pulse_segments=segments,
            gain=gain,
        )
        acq._fs_multiplier = multiplier
        return acq

    return _make_acq
