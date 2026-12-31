from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..preprocess.base import Preprocessor
from ..preprocess.detrend import Detrend
from ..preprocess.resample import Resample


@dataclass(frozen=True)
class PulseSegment:
    """A contiguous command segment of an acquisition.

    Segments are ordered chronologically and cover the full acquisition.
    Even indexed segments are baseline or inter-pulse segments and odd
    indexed segments are command-on segments, so segment 0 is the baseline
    before the first pulse, segment 1 is the first pulse and segment 3 is
    the second pulse of a paired pulse acquisition.

    Times are stored in milliseconds so that they stay valid when the
    acquisition is resampled. Sample-space indices are derived on demand
    from the current sampling rate.

    Attributes:
        start: Start of the segment in ms relative to the acquisition start.
        duration: Length of the segment in ms.
        amp: Command amplitude of the segment in pA or mV. Baseline and
            inter-pulse segments have an amplitude of 0.
        seg_type: Type of the command segment, either "step", "ramp" or
            "other".
    """

    start: float
    duration: float
    amp: float
    seg_type: Literal["step", "ramp", "other"] = "step"

    @property
    def end(self) -> float:
        """End of the segment in ms (``start + duration``)."""
        return self.start + self.duration


@dataclass(frozen=True)
class DigitalPulse:
    """A pulse on a digital output, e.g. the trigger of a stimulator or a light.

    Attributes:
        start: Start of the pulse in ms relative to the acquisition start.
        duration: Length of the pulse in ms.
        channel: Number of the digital output.
    """

    start: float
    duration: float
    channel: int

    @property
    def end(self) -> float:
        """End of the pulse in ms (``start + duration``)."""
        return self.start + self.duration


def build_pulse_segments(
    amp: float,
    delay: float,
    width: float,
    num_pulses: int,
    isi: float,
    trace_ms: float,
    ramp: bool,
) -> list[PulseSegment]:
    """Build the pulse segment list of an acquisition with a regular pulse train.

    Segments are chronological and contiguous. Segment 0 is the
    baseline before the first pulse, segment 1 is the first pulse and
    every following odd indexed segment is the next pulse of a pulse
    train, so paired pulse data has its pulses at segment 1 and
    segment 3.
    """
    seg_type: Literal["step", "ramp"] = "ramp" if ramp else "step"
    segments = [PulseSegment(0.0, max(delay, 0.0), 0.0, "step")]
    for k in range(num_pulses):
        pulse_start = max(delay + k * isi, 0.0)
        pulse_end = min(pulse_start + width, trace_ms)
        segments.append(
            PulseSegment(pulse_start, max(pulse_end - pulse_start, 0.0), amp, seg_type)
        )
        if k < num_pulses - 1:
            gap_end = max(delay + (k + 1) * isi, pulse_end)
            segments.append(
                PulseSegment(pulse_end, max(gap_end - pulse_end, 0.0), 0.0, "step")
            )
    last_end = segments[-1].end
    if last_end < trace_ms:
        segments.append(PulseSegment(last_end, trace_ms - last_end, 0.0, "step"))
    return segments


@dataclass
class AcquisitionData:
    """Raw acquisition data and metadata.

    Attributes:
        acq_number: Number of the acquisition within the experiment.
        array: Raw acquisition data.
        epoch: Epoch the acquisition belongs to.
        name: Name of the acquisition.
        pulse_pattern: Index of the pulse pattern used by the acquisition.
        rc_amp: Amplitude of the access resistance check pulse.
        rc_check_pulse_end_index: End of the access resistance check pulse
            in samples. Equal to ``rc_check_pulse_start_index`` when the
            acquisition does not contain a check pulse.
        rc_check_pulse_start_index: Start of the access resistance check
            pulse in samples.
        _fs: Sampling rate of the raw acquisition in Hz.
        time_stamp: Time of the acquisition.
        pulse_segments: Chronologically ordered command segments, see
            :class:`PulseSegment`.
        acq_type: Type of the command pulse.
        cycle: Cycle of the acquisition within its epoch.
        gain: Gain applied to the raw acquisition data.
        offset: Offset applied to the raw acquisition data.
        units: Units of the acquisition data.
        digital_pulses: Pulses on the digital outputs, ordered by start. Only
            ABF files have them.
        sweep: Index of the sweep in its file, starting at 0. ``None`` for file
            types with one acquisition per file.
        n_sweeps: Number of sweeps in the file, or ``None``.
    """

    acq_number: int
    array: np.ndarray
    epoch: int
    name: str
    pulse_pattern: int
    rc_amp: float
    rc_check_pulse_end_index: int
    rc_check_pulse_start_index: int
    _fs: float = field(repr=False)
    time_stamp: str | float
    pulse_segments: list[PulseSegment]
    acq_type: Literal["step", "ramp", "other"] = "other"
    cycle: int = 0
    gain: float = 1.0
    offset: float = 0.0
    units: str = "mV"
    digital_pulses: list[DigitalPulse] = field(default_factory=list)
    sweep: int | None = None
    n_sweeps: int | None = None

    _fs_multiplier: float = field(default=1.0, repr=False)

    _preprocessors: list[Preprocessor] = field(default_factory=list)

    # Array, settings and result of the last preprocessing run.
    _cache: tuple[np.ndarray, tuple, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def fs(self):
        return self._fs * self._fs_multiplier

    @property
    def pulse_start_index(self) -> int:
        """Start of the first pulse (segment 1) in samples.

        Deprecated compat property, prefer ``pulse_segments`` and
        ``pulse_indices``.
        """
        try:
            return int(round(self.pulse_segments[1].start * self.fs / 1000))
        except IndexError:
            return 0

    @property
    def pulse_end_index(self) -> int:
        """End of the first pulse (segment 1) in samples.

        Deprecated compat property, prefer ``pulse_segments`` and
        ``pulse_indices``.
        """
        try:
            return int(round(self.pulse_segments[1].end * self.fs / 1000))
        except IndexError:
            return int(self.array.size * self._fs_multiplier)

    @property
    def pulse_amp(self) -> float:
        """Amplitude of the first pulse (segment 1).

        Deprecated compat property, prefer ``pulse_segments[1].amp``.
        """
        try:
            return self.pulse_segments[1].amp
        except IndexError:
            return 0.0

    @property
    def amp_start(self) -> float:
        """Command level during the baseline segment (segment 0).

        Deprecated compat property, prefer ``pulse_segments[0].amp``.
        """
        try:
            return self.pulse_segments[0].amp
        except IndexError:
            return 0.0

    @property
    def num_pulses(self) -> int:
        """Number of command-on (odd indexed) segments."""
        return sum(1 for i in range(1, len(self.pulse_segments), 2))

    def pulse_indices(self, segment: int = 1) -> tuple[int, int]:
        """Sample-space ``(start, end)`` window of pulse segment ``segment``."""
        seg = self.pulse_segments[segment]
        start = int(round(seg.start * self.fs / 1000))
        end = int(round(seg.end * self.fs / 1000))
        return start, end

    @property
    def s_r_c(self):
        return self.fs / 1000

    @property
    def acquisition(self) -> np.ndarray:
        """Acquisition after gain, offset and preprocessing.

        The trace is computed once and returned again until the array, gain,
        offset, sampling rate, RC window or a preprocessor (or one of its
        settings) changes. It is read-only; copy it before modifying it. After
        changing ``array`` in place, call :meth:`clear_cache`.
        """
        settings = (
            self.gain,
            self.offset,
            self._fs,
            self.rc_check_pulse_start_index,
            self.rc_check_pulse_end_index,
            repr(self._preprocessors),
        )
        if self._cache is not None:
            array, cached_settings, trace = self._cache
            if array is self.array and cached_settings == settings:
                return trace

        data = self._raw(self.array) * self.gain + self.offset
        fs = self._fs
        for preprocessor in self._preprocessors:
            data = preprocessor(data, fs)
            if isinstance(preprocessor, Resample):
                fs *= preprocessor.fs_multiplier
        self._fs_multiplier = fs / self._fs
        # A view, so an array owned by a preprocessor stays writeable.
        trace = np.asarray(data).view()
        trace.flags.writeable = False
        self._cache = (self.array, settings, trace)
        return trace

    def clear_cache(self) -> None:
        """Recompute :attr:`acquisition` on the next read."""
        self._cache = None

    def _raw(self, array: np.ndarray) -> np.ndarray:
        """The array without the access resistance check at its end."""
        if self.rc_check_pulse_start_index != self.rc_check_pulse_end_index:
            return array[: self.rc_check_pulse_start_index]
        return array

    def get_baseline(self, step: int | None = None) -> np.ndarray:
        """Baseline of the acquisition after preprocessing.

        Runs the first ``step`` preprocessors (all of them by default) on
        the raw acquisition and returns the baseline recorded by the last
        ``Detrend`` preprocessor. When no detrending ran, the processed
        data itself is returned as the baseline.
        """
        data = self._raw(self.array) * self.gain
        if step is None:
            step = len(self._preprocessors)
        fs = self._fs
        baseline: np.ndarray | None = None
        for preprocessor in self._preprocessors[:step]:
            data = preprocessor(data, fs)
            if isinstance(preprocessor, Resample):
                fs *= preprocessor.fs_multiplier
            if isinstance(preprocessor, Detrend):
                baseline = preprocessor.baseline_
        if baseline is None:
            return data
        return baseline

    def clear_preprocessors(self) -> None:
        """Remove all preprocessing steps."""
        self._preprocessors.clear()
        self._fs_multiplier = 1.0

    def add_preprocessor(
        self, preprocessor: Preprocessor | list[Preprocessor]
    ) -> "AcquisitionData":
        """Add a preprocessing step. Returns self for chaining."""
        if isinstance(preprocessor, Preprocessor):
            self._preprocessors.append(preprocessor)
        else:
            self._preprocessors.extend(preprocessor)
        return self
