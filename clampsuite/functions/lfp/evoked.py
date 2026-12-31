from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from ..evoked_trace import baseline_and_noise, pulse_indices, remove_artifacts

# The slope is fitted between these fractions of the amplitude.
_SLOPE_RANGE = (0.1, 0.9)
# Fewer samples do not give a meaningful line.
_MIN_SLOPE_SAMPLES = 3


@dataclass(frozen=True)
class LFPResponse:
    """The field response to one pulse.

    Indices are samples of the trace, -1 when something was not found.
    Amplitudes are relative to the baseline and negative, like the response. Values
    that were not found are NaN.

    Attributes:
        pulse_index: Start of the pulse.
        fv_index: Peak of the fiber volley, or the middle of its window for a mean.
        fv_amplitude: Amplitude of the fiber volley (mV).
        fv_is_mean: Whether the amplitude is the mean of the fiber volley window,
            because the volley has no dip of its own.
        fp_index: Peak of the field potential.
        fp_amplitude: Amplitude of the field potential (mV).
        slope_start: Where the field potential starts, after the fiber volley.
        fit_start: First sample of the slope fit.
        fit_end: End of the slope fit (exclusive).
        slope: Slope of the field potential (mV/ms).
        intercept: Value of the fitted line at the pulse, relative to the baseline.
    """

    pulse_index: int
    fv_index: int = -1
    fv_amplitude: float = np.nan
    fv_is_mean: bool = False
    fp_index: int = -1
    fp_amplitude: float = np.nan
    slope_start: int = -1
    fit_start: int = -1
    fit_end: int = -1
    slope: float = np.nan
    intercept: float = np.nan

    @property
    def slope_ratio(self) -> float:
        """Slope divided by the fiber volley amplitude (1/ms)."""
        return self.slope / self.fv_amplitude


class EvokedLFP:
    """Measures the field response to every pulse of one trace.

    The response is a small fiber volley followed by a larger field potential, both
    negative. Positive responses are not found. All levels are relative to the mean
    of the ``baseline_window`` before the first pulse, also for later pulses.

    - Field potential: the minimum of ``field_potential_window``.
    - Fiber volley: the first dip before the field potential that is wide enough and
      above the noise, or else the minimum of the fiber volley window. When that is
      at the end of the window, the volley is a shoulder on the rise of the field
      potential, common after a low-pass filter, and the mean of the window is used.
      A field potential without a volley can look the same. The volley is only
      searched when there is a field potential.
    - Slope start: the highest bump between the two, or else ``slope_delay`` after
      the volley. Without a volley it is the highest point before the field
      potential.
    - Slope: a line through the samples between 10 and 90 % of the amplitude from the
      slope start to the peak. Both limits are searched backwards from the peak.

    Any other minimum on the edge of its window is the flank of something else and
    does not count. Low-pass filter noisy traces first: single noisy samples can pass for a
    fiber volley and shorten the slope fit.

    Args:
        data: The trace.
        sample_rate: Sampling rate in Hz.
        pulse_starts: Start of every pulse in ms.
        baseline_window: Length of the baseline before the first pulse in ms.
        artifact_window: Time after each pulse start that is ignored, in ms. The
            trace is replaced by a straight line there.
        field_potential_window: Start and end of the field potential search after
            each pulse in ms. It ends earlier when the next pulse does.
        fiber_volley_window: Earliest start and latest end of the fiber volley
            search after each pulse in ms.
        fiber_volley_gap: The fiber volley search ends this long before the field
            potential, in ms.
        early_field_potential: Field potentials before this time after the pulse, in
            ms, use ``early_fiber_volley_gap`` instead.
        early_fiber_volley_gap: See ``early_field_potential``.
        min_width: Shortest dip or bump, at half height, in ms.
        slope_delay: Slope start after the fiber volley when there is no bump, in ms.
        field_potential_threshold: A field potential is found when it is larger than
            this many standard deviations of the baseline noise.
        fiber_volley_threshold: The same for the fiber volley.
    """

    def __init__(
        self,
        data: np.ndarray,
        sample_rate: float,
        pulse_starts: Sequence[float] | np.ndarray,
        baseline_window: float = 50.0,
        artifact_window: float = 0.5,
        field_potential_window: tuple[float, float] = (4.4, 20.0),
        fiber_volley_window: tuple[float, float] = (0.9, 49.0),
        fiber_volley_gap: float = 4.0,
        early_field_potential: float = 7.4,
        early_fiber_volley_gap: float = 2.0,
        min_width: float = 0.5,
        slope_delay: float = 1.0,
        field_potential_threshold: float = 4.0,
        fiber_volley_threshold: float = 3.0,
    ):
        for name, window in (
            ("field potential", field_potential_window),
            ("fiber volley", fiber_volley_window),
        ):
            if not 0 <= window[0] < window[1]:
                raise ValueError(f"The {name} window must end after it starts")
        self.data = np.asarray(data, dtype=float)
        self.sample_rate = sample_rate
        self.s_r_c = sample_rate / 1000
        self.baseline_window = baseline_window
        self.artifact_window = artifact_window
        self.field_potential_window = field_potential_window
        self.fiber_volley_window = fiber_volley_window
        self.fiber_volley_gap = fiber_volley_gap
        self.early_field_potential = early_field_potential
        self.early_fiber_volley_gap = early_fiber_volley_gap
        self.min_width = min_width
        self.slope_delay = slope_delay
        self.field_potential_threshold = field_potential_threshold
        self.fiber_volley_threshold = fiber_volley_threshold

        self._pulses = pulse_indices(pulse_starts, self.s_r_c, self.data.size)
        self._ends = np.r_[self._pulses[1:], self.data.size]
        first = self._pulses[0]
        self.baseline, self.noise = baseline_and_noise(
            self.data[max(first - self._samples(baseline_window), 0) : first]
        )
        self._hidden = self._samples(artifact_window)
        clean = remove_artifacts(self.data, self._pulses, self._hidden)
        # Baseline at zero and responses upwards.
        self._trace = self.baseline - clean
        self.responses: list[LFPResponse] = []

    def analyze(self) -> list[LFPResponse]:
        """Measure every response, in the order of the pulses."""
        self.responses = [
            self._measure(int(pulse), int(end))
            for pulse, end in zip(self._pulses, self._ends, strict=True)
        ]
        return self.responses

    def slope_line(self, response: LFPResponse) -> tuple[np.ndarray, np.ndarray]:
        """Sample indices and values of a slope fit, in the frame of the trace."""
        index = np.arange(response.fit_start, response.fit_end)
        x = (index - response.pulse_index) / self.s_r_c
        return index, response.intercept + response.slope * x + self.baseline

    def _samples(self, ms: float) -> int:
        return int(round(ms * self.s_r_c))

    def _measure(self, pulse: int, end: int) -> LFPResponse:
        response = LFPResponse(pulse_index=pulse)
        fp = self._field_potential(pulse, end)
        if fp is None:
            return response
        fv, amplitude, is_mean = self._fiber_volley(pulse, fp)
        if fv is not None:
            response = replace(
                response, fv_index=fv, fv_amplitude=-amplitude, fv_is_mean=is_mean
            )
        start = self._slope_start(pulse, fv, fp)
        response = replace(
            response,
            fp_index=fp,
            fp_amplitude=-float(self._trace[fp]),
            slope_start=start,
        )
        return self._fit_slope(response)

    def _peak(self, start: int, end: int, threshold: float) -> int | None:
        """Largest response in a window, if it is above the noise."""
        if end - start < 3:
            return None
        peak = start + int(np.argmax(self._trace[start:end]))
        if peak in (start, end - 1) or self._trace[peak] <= threshold * self.noise:
            return None
        return peak

    def _field_potential(self, pulse: int, end: int) -> int | None:
        start, stop = (pulse + self._samples(t) for t in self.field_potential_window)
        start, stop = max(start, pulse + self._hidden), min(stop, end)
        peak = self._peak(start, stop, self.field_potential_threshold)
        # A larger positive deflection: this is not a negative response.
        if peak is None or -self._trace[start:stop].min() >= self._trace[peak]:
            return None
        return peak

    def _fiber_volley(self, pulse: int, fp: int) -> tuple[int | None, float, bool]:
        """Index and size of the volley, and whether it is the mean of the window."""
        early = fp < pulse + self._samples(self.early_field_potential)
        gap = self.early_fiber_volley_gap if early else self.fiber_volley_gap
        start, stop = (pulse + self._samples(t) for t in self.fiber_volley_window)
        # Dips closer to the field potential are noise on its rise.
        stop = min(stop, fp - self._samples(gap))
        for dip in pulse + self._bumps(self._trace[pulse:fp]):
            large = self._trace[dip] > self.fiber_volley_threshold * self.noise
            if pulse + self._hidden < dip < stop and large:
                return int(dip), float(self._trace[dip]), False
        start = max(start, pulse + self._hidden)
        peak = self._peak(start, stop, self.fiber_volley_threshold)
        if peak is not None:
            return peak, float(self._trace[peak]), False
        window = self._trace[start:stop]
        if window.size >= 3 and int(np.argmax(window)) == window.size - 1:
            mean = float(np.mean(window))
            if mean > self.fiber_volley_threshold * self.noise:
                return (start + stop) // 2, mean, True
        return None, np.nan, False

    def _bumps(self, y: np.ndarray) -> np.ndarray:
        """Local maxima that are at least ``min_width`` wide."""
        width = max(self._samples(self.min_width), 1)
        return signal.find_peaks(y, width=width)[0]

    def _slope_start(self, pulse: int, fv: int | None, fp: int) -> int:
        if fv is None:
            first = pulse + self._hidden
            return first + int(np.argmin(self._trace[first:fp]))
        # The response points upwards, so the bump between the two is a dip here.
        bumps = fv + self._bumps(-self._trace[fv:fp])
        if bumps.size:
            return int(bumps[np.argmin(self._trace[bumps])])
        return min(fv + self._samples(self.slope_delay), fp - 1)

    def _fit_slope(self, response: LFPResponse) -> LFPResponse:
        start, fp = response.slope_start, response.fp_index
        y = self._trace[start : fp + 1] - self._trace[start]
        if y[-1] <= 0:
            return response
        low, high = (fraction * y[-1] for fraction in _SLOPE_RANGE)
        # Both exist: the first sample is zero.
        last = int(np.flatnonzero(y < high)[-1])
        first = int(np.flatnonzero(y[: last + 1] < low)[-1]) + 1
        if last + 1 - first < _MIN_SLOPE_SAMPLES:
            return response
        index = np.arange(start + first, start + last + 1)
        x = (index - response.pulse_index) / self.s_r_c
        slope, intercept = np.polyfit(x, -self._trace[index], 1)
        if slope >= 0:  # Only noise between the limits.
            return response
        return replace(
            response,
            fit_start=int(index[0]),
            fit_end=int(index[-1]) + 1,
            slope=float(slope),
            intercept=float(intercept),
        )
