from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeAlias, TypedDict

import numpy as np
from scipy import signal

from .curve_fit import DExpDecay, SExpDecay
from .curve_fit.psc_fit import _detect_pos_neg, _fit_psc, psc_sexp
from .general import charge_transfer

Direction: TypeAlias = Literal["positive", "negative"]
PeakStatistic: TypeAlias = Literal["max", "mean", "median"]


class _EventCore(TypedDict):
    peak_x: float
    peak_y: float
    amplitude: float


class Event(_EventCore, total=False):
    """PSC event. Keys beyond the core triple are populated only by some of
    the detection functions, so they are non-total."""

    baseline: float
    start_x: float
    rise_time: float
    end_x: float


def find_peak_window(
    array,
    peak_direction,
    window_start,
    window_end,
    statistic: Literal["max", "mean", "median"] = "mean",
):
    """Peak y value (and x coordinate) within one window of the trace.

    For ``statistic="max"`` the peak is the window maximum (``positive``)
    or minimum (``negative``) and ``peak_x`` the matching sample index;
    for ``mean``/``median`` it is the window statistic and ``peak_x`` the
    window midpoint.  Unknown statistics or directions raise
    ``ValueError``.
    """
    if statistic == "max":
        if peak_direction == "positive":
            peak_y = np.max(array[window_start:window_end])
            peak_x = np.argmax(array[window_start:window_end]) + window_start
        elif peak_direction == "negative":
            peak_y = np.min(array[window_start:window_end])
            peak_x = np.argmin(array[window_start:window_end]) + window_start
        else:
            raise ValueError("Direction not recognized, must be positive or negative")
    else:
        if statistic == "mean":
            peak_y = np.mean(array[window_start:window_end])
        elif statistic == "median":
            peak_y = np.median(array[window_start:window_end])
        else:
            raise ValueError("Statistic not recognized, must be max, mean or median")
        peak_x = (window_start + window_end) / 2
    return peak_x, peak_y


def _iterative_peak_window(
    y: np.ndarray,
    pulse_starts: np.ndarray,
    window_starts: np.ndarray,
    window_ends: np.ndarray,
    sample_rate: float,
    baseline_size: float = 10,
    statistic: Literal["max", "mean", "median"] = "mean",
    direction: Literal["positive", "negative"] | None = None,
) -> list[Event]:
    """
    Iteratively finds the peak by taking the max, mean or median within a
    window of data.

    Args:
        y (np.ndarray): Acquisition data.
        pulse_starts (np.ndarray): Start of pulses in milliseconds.
        window_starts (np.ndarray): Start of windows in milliseconds.
        window_ends (np.ndarray): End of windows in milliseconds.
        sample_rate (float): Sample rate of data.
        baseline_size (float, optional): Size of the baseline before the
            pulse in milliseconds. Defaults to 10.
        statistic (Literal["max", "mean", "median"], optional): Statistic
            of the window. Defaults to "mean".
        direction (Literal["positive", "negative"] | None, optional):
            Peak polarity; auto-detected from the trace when None.
            Defaults to None.

    Returns:
        list[Event]: One event per pulse window, with ``peak_x`` in
        samples and ``amplitude`` relative to the pre-pulse baseline
        (the ``baseline_size`` window ends at the pulse start).  A pulse
        closer to the trace start than ``baseline_size`` wraps the
        baseline slice to an empty range and yields a NaN amplitude.
    """
    if direction is None:
        direction = _detect_pos_neg(y)
    peaks = []
    s_r_c = sample_rate / 1000
    baseline_size = int(baseline_size * s_r_c)
    for pstart, start, end in zip(pulse_starts, window_starts, window_ends):
        start = int(start * s_r_c)
        end = int(end * s_r_c)
        pstart = int(pstart * s_r_c)
        peak_x, peak_y = find_peak_window(y, direction, start, end, statistic)
        baseline = np.mean(y[pstart - baseline_size - 1 : pstart])
        amplitude = np.abs(peak_y - baseline)
        temp = Event(
            peak_x=peak_x,
            peak_y=peak_y,
            amplitude=amplitude,
        )
        peaks.append(temp)
    return peaks


def iterative_peak_window(
    y: np.ndarray,
    window_offset: float,
    window_size: float,
    pulse_starts: np.ndarray,
    sample_rate: float,
    baseline_size: float = 10,
    statistic: Literal["max", "mean", "median"] = "mean",
    direction: Literal["positive", "negative"] | None = None,
):
    window_starts = np.array(pulse_starts) + window_offset
    window_ends = np.array(window_starts) + window_size
    peaks = _iterative_peak_window(
        y,
        pulse_starts,
        window_starts,
        window_ends,
        sample_rate,
        baseline_size,
        statistic,
        direction,
    )

    s_r_c = sample_rate / 1000
    for i in peaks:
        i["peak_x"] /= s_r_c
    return peaks


def iterative_peak_prominence(
    y: np.ndarray,
    height: float,
    prominence: float,
    distance: int,
) -> list[Event]:
    """Detect events with ``scipy.signal.find_peaks`` prominence criteria.

    .. caution::
       Known-broken detection semantics, kept as-is pending a rework
       (in-code note carried since the old package): on a train of
       negative-going events ``find_peaks`` fires on the *onsets* (the
       inter-event points where the trace crosses back toward baseline),
       not on the event peaks, so ``peak_y`` is the residual tail of the
       previous event; ``amplitude`` subtracts the *left-base index*
       (not its sample value) from ``peak_y``; non-last ``end_x``
       subtracts the *next* event's left base; and non-last ``rise_time``
       is simply the ``start_x`` index.  Only the last detected event
       carries meaningful ``end_x``/``rise_time``.
    """
    peaks, props = signal.find_peaks(
        y, height=height, prominence=prominence, distance=(distance)
    )

    events = []
    for i in np.arange(len(peaks)):
        if i < (len(peaks) - 1):
            temp = Event(
                peak_x=peaks[i],
                peak_y=y[peaks[i]],
                amplitude=np.abs(y[peaks[i]] - props["left_bases"][i]),
                start_x=props["left_bases"][i],
                rise_time=props["left_bases"][i],
                end_x=(peaks[i] - props["left_bases"][i + 1]),
            )
        else:
            temp = Event(
                peak_x=peaks[i],
                peak_y=y[peaks[i]],
                amplitude=np.abs(y[peaks[i]] - props["left_bases"][i]),
                start_x=props["left_bases"][i],
                end_x=props["right_bases"][i],
                rise_time=(peaks[i] - props["left_bases"][i]),
            )
        events.append(temp)
    return events


class CurveFitDataSExp(TypedDict):
    amplitude: float
    rise_tau: float
    decay_tau: float
    rise_power: float


def iterative_full_fit(
    y: np.ndarray,
    pulse_starts: np.ndarray,
    offset: float,
    sample_rate: float,
    direction: Literal["positive", "negative"] | None = None,
):
    """Fit every event of a multi-event trace with ``_fit_psc`` in
    sequence, subtracting each fitted event from the trace before fitting
    the next one.

    Args:
        y (np.ndarray): array of y
        pulse_starts (np.ndarray): pulse starts in milliseconds
        offset (float): time between each pulse start and the event onset
            in milliseconds; the fit window for event i runs from
            ``pulse_starts[i] + offset`` to ``pulse_starts[i + 1]`` (the
            last event runs to the last start plus the largest
            pulse-to-pulse gap, and a single event to the end of the trace)
        sample_rate (float, int): sample rate
        direction (Literal["positive", "negative"] | None, optional):
            event polarity; auto-detected from the trace when None

    Returns:
        list[CurveFitDataSExp]: one amplitude/rise_tau/decay_tau/
        rise_power record per pulse.
    """
    y = y.copy()
    s_r_c = sample_rate / 1000
    if direction is None:
        direction = _detect_pos_neg(y)
    pulse_ends = np.asarray(pulse_starts, dtype=float)[1:]
    pulse_starts = np.asarray(pulse_starts, dtype=float) + offset
    if pulse_ends.size:
        last_end = pulse_ends[-1] + np.max(np.diff(pulse_starts))
    else:
        last_end = y.size / s_r_c
    pulse_ends = np.r_[pulse_ends, last_end]
    fit_vals = []
    for start, end in zip(pulse_starts, pulse_ends):
        popt = _fit_psc(y, start, end, sample_rate, direction)
        size = y.size - int(start * s_r_c)
        x = np.arange(size) / s_r_c
        temp = psc_sexp(x, *popt)
        y[int(start * s_r_c) :] -= temp
        fit_vals.append(
            CurveFitDataSExp(
                amplitude=popt[0],
                rise_tau=popt[1],
                decay_tau=popt[2],
                rise_power=popt[3],
            )
        )
    return fit_vals


# A decay is extrapolated only once it has dropped below this fraction of its peak.
# Before that its time course is unknown, and holding the last level is closer.
_MIN_DECAY = 0.8
# Two exponentials need this many decay time constants of data. With less, one
# exponential extrapolates better.
_MIN_TAUS = 2
# Decay fits start below this fraction of the peak, past its rounded top.
_FIT_START = 0.9
# Real decays are not exact exponentials. Only larger differences from the fit are
# treated as something else than the decay.
_OUTLIER = 0.05


@dataclass(frozen=True)
class EvokedResponse:
    """One evoked response.

    Indices are samples of the trace and times are in ms. ``amplitude``, ``tail``,
    ``charge`` and ``rise_rate`` are positive in the direction of the response.
    Values that cannot be measured are NaN.

    Attributes:
        pulse_index: Start of the pulse.
        end_index: End of the response: the next pulse or the end of the trace.
        peak_index: Peak, or the middle of the window for a mean or median.
        amplitude: Peak above the decay of the earlier responses (pA).
        tail: Level of that decay at the peak (pA).
        failure: Whether the amplitude is not above the noise.
        onset_index: Where the line through 20 and 80 % of the rise crosses zero.
        latency: Time from the pulse to the onset.
        rise_time: 20-80 % rise time.
        rise_rate: Slope between 20 and 80 % of the rise (pA/ms).
        est_tau: Time from the peak until the response is at 1/e of its amplitude.
        charge: Integral of the response (fC).
        decay_fit: Fitted decay, or ``None``.
        decay_start: First sample of the decay fit.
        decay_end: End of the decay fit.
        decay_r2: R squared of the decay fit.
    """

    pulse_index: int
    end_index: int
    peak_index: int
    amplitude: float
    tail: float
    failure: bool
    charge: float
    onset_index: float = np.nan
    latency: float = np.nan
    rise_time: float = np.nan
    rise_rate: float = np.nan
    est_tau: float = np.nan
    decay_fit: SExpDecay | DExpDecay | None = None
    decay_start: int = -1
    decay_end: int = -1
    decay_r2: float = np.nan

    def decay_params(self) -> tuple[float, float, float, float]:
        """Weighted tau, fast tau, slow tau (ms) and fast fraction of the fit.

        The weighted tau is the mean of both taus weighted by their amplitudes. A
        single exponential has only that one. The amplitudes are those at the start
        of the fit, just past the peak. A slow tau is at most the length of
        the fit; at that limit it was not resolved.
        """
        if isinstance(self.decay_fit, SExpDecay):
            return self.decay_fit.params.tau, np.nan, np.nan, np.nan
        if isinstance(self.decay_fit, DExpDecay):
            fit = self.decay_fit.params
            fast = fit.tau_slow * fit.multiplier
            fraction = fit.amplitude_fast / (fit.amplitude_fast + fit.amplitude_slow)
            weighted = fraction * fast + (1 - fraction) * fit.tau_slow
            return weighted, fast, fit.tau_slow, fraction
        return np.nan, np.nan, np.nan, np.nan


def fit_psc_decay(
    x: np.ndarray,
    y: np.ndarray,
    exponentials: Literal[1, 2],
    noise: float = 0.0,
    longest: float | None = None,
) -> SExpDecay | DExpDecay | None:
    """Fit a decay to zero, starting at ``x = 0``.

    Args:
        x: Time in ms.
        y: Positive-going decay with a baseline of zero.
        exponentials: Number of exponentials.
        noise: Standard deviation of the noise. Points more than 3 of them
            and 5 % of the amplitude away from the fit count less, e.g. a
            spontaneous event in the decay.
        longest: Longest slow tau of two exponentials in ms. ``None`` uses the length
            of the data: a slower component cannot be told from an offset.

    Returns:
        The fit, or ``None`` when it failed.
    """
    if y.size <= 5 or y[0] <= 0:
        return None
    amplitude = float(y[0])
    decayed = np.flatnonzero(y < amplitude / np.e)
    tau = float(x[decayed[0]] if decayed.size else x[-1])
    top, length = 3 * amplitude, float(x[-1])
    if longest is None:
        longest = length
    # The offset is fixed: on a short window it cannot be told from a slow decay.
    zero = 1e-9 * amplitude
    fit: SExpDecay | DExpDecay
    if exponentials == 1:
        fit = SExpDecay()
        p0 = [amplitude, tau, 0.0]
        bounds = ([0.0, 1e-3, -zero], [top, 20 * length, zero])
    else:
        fit = DExpDecay()
        p0 = [0.8 * amplitude, 0.2 * amplitude, min(3 * tau, length / 2), 0.3, 0.0]
        bounds = ([0.0, 0.0, 1e-3, 1e-3, -zero], [top, top, longest, 1.0, zero])
    fit.fit(
        x,
        y,
        bounds=bounds,
        p0=p0,
        x_scale="jac",
        loss="soft_l1",
        f_scale=max(3 * noise, _OUTLIER * amplitude),
        max_nfev=500,
    )
    return fit if fit._fit_success else None


class EvokedPSC:
    """Measures the response to every pulse of one voltage-clamp trace.

    All levels are relative to the mean of the ``baseline_window`` before the first
    pulse. A response that starts on the decay of the earlier ones is measured above
    that decay: the decay is fitted from the last peak to the pulse and extrapolated.
    The fit covers the sum of all earlier responses, so errors do not add up along a
    train.

    - Two exponentials are used, or one when less than two decay time constants are
      visible before the pulse.
    - When the last response has not dropped to 80 % of its peak by the next pulse,
      its level just before the pulse is used instead of an extrapolation.

    Args:
        data: The trace.
        sample_rate: Sampling rate in Hz.
        pulse_starts: Start of every pulse in ms.
        direction: Direction of the responses. ``None`` uses the largest deflection
            from the baseline in the peak windows.
        baseline_window: Length of the baseline before the first pulse in ms.
        artifact_window: Time after each pulse start that is ignored, in ms. The
            trace is replaced by a straight line there.
        peak_window: Start and end of the peak search after each pulse in ms. It
            ends earlier when the next pulse does.
        peak_statistic: ``"max"`` finds the peak; ``"mean"`` and ``"median"`` use the
            whole window.
        peak_average: Length around the peak that is averaged in ms.
        failure_threshold: A response is a failure when its amplitude is not above
            this many standard deviations of the baseline noise.
        subtract_tail: Measure above the decay of the earlier responses. ``False``
            measures above the baseline.
        charge_window: Time after each pulse start to integrate in ms. ``None`` uses
            the shortest time between two pulses, so that all pulses are comparable,
            and the rest of the trace for a single pulse.
        curve_fit_decay: Number of exponentials of the decay fit; 0 for no fit.
    """

    def __init__(
        self,
        data: np.ndarray,
        sample_rate: float,
        pulse_starts: Sequence[float] | np.ndarray,
        direction: Direction | None = None,
        baseline_window: float = 50.0,
        artifact_window: float = 1.0,
        peak_window: tuple[float, float] = (0.0, 100.0),
        peak_statistic: PeakStatistic = "max",
        peak_average: float = 0.5,
        failure_threshold: float = 4.0,
        subtract_tail: bool = True,
        charge_window: float | None = None,
        curve_fit_decay: Literal[0, 1, 2] = 1,
    ):
        if direction not in (None, "positive", "negative"):
            raise ValueError("Direction not recognized, must be positive or negative")
        self.data = np.asarray(data, dtype=float)
        self.sample_rate = sample_rate
        self.s_r_c = sample_rate / 1000
        self.pulse_starts = np.asarray(pulse_starts, dtype=float)
        self.baseline_window = baseline_window
        self.artifact_window = artifact_window
        self.peak_window = peak_window
        self.peak_statistic: PeakStatistic = peak_statistic
        self.peak_average = peak_average
        self.failure_threshold = failure_threshold
        self.subtract_tail = subtract_tail
        self.charge_window = charge_window
        self.curve_fit_decay = curve_fit_decay

        self._pulses = self._pulse_indices()
        self._ends = np.r_[self._pulses[1:], self.data.size]
        self._windows = self._peak_windows()
        first = self._pulses[0]
        baseline = self.data[max(first - self._samples(baseline_window), 0) : first]
        self.baseline = float(np.mean(baseline))
        # The median ignores spontaneous events in the baseline.
        deviation = np.abs(baseline - np.median(baseline))
        self.noise = float(1.4826 * np.median(deviation))

        clean = self._without_artifacts() - self.baseline
        if direction is None:
            peaks = np.concatenate([clean[start:end] for start, end in self._windows])
            direction = "positive" if peaks.max() > -peaks.min() else "negative"
        self.direction: Direction = direction
        self.sign = 1 if direction == "positive" else -1
        # Baseline at zero and responses upwards, whatever their direction.
        self._trace = clean * self.sign
        self._tail = np.zeros_like(self._trace)
        self.responses: list[EvokedResponse] = []

    def analyze(self) -> list[EvokedResponse]:
        """Measure every response, in the order of the pulses."""
        self._tail = np.zeros_like(self._trace)
        self.responses = []
        last: EvokedResponse | None = None
        for number, pulse in enumerate(self._pulses):
            if self.subtract_tail and last is not None:
                self._tail[pulse:] = self._extrapolate(last.peak_index, pulse)
            response = self._measure(number)
            self.responses.append(response)
            # After a failure the decay of the last real response continues.
            if not response.failure:
                last = response
        return self.responses

    def tail(self) -> np.ndarray:
        """Decay of the earlier responses under each response, in the frame of the
        trace. It equals the baseline where there is none.
        """
        return self._tail * self.sign + self.baseline

    def decay(self, response: EvokedResponse) -> tuple[np.ndarray, np.ndarray]:
        """Sample indices and values of a decay fit, in the frame of the trace."""
        if response.decay_fit is None:
            return np.array([], dtype=int), np.array([])
        index = np.arange(response.decay_start, response.decay_end)
        fit = response.decay_fit.predict(np.arange(index.size) / self.s_r_c)
        return index, (fit + self._tail[index]) * self.sign + self.baseline

    def _samples(self, ms: float) -> int:
        return int(round(ms * self.s_r_c))

    def _pulse_indices(self) -> np.ndarray:
        if self.pulse_starts.ndim != 1 or self.pulse_starts.size == 0:
            raise ValueError("At least one pulse start is needed")
        pulses = np.round(self.pulse_starts * self.s_r_c).astype(int)
        if np.any(np.diff(pulses) <= 0):
            raise ValueError("Pulse starts must increase")
        if pulses[0] < 2 or pulses[-1] >= self.data.size:
            raise ValueError(
                "Pulses must start inside the trace, with a baseline before the first"
            )
        return pulses

    def _peak_windows(self) -> list[tuple[int, int]]:
        start = self._samples(max(self.peak_window[0], self.artifact_window))
        length = self._samples(self.peak_window[1])
        windows = []
        for pulse, end in zip(self._pulses, self._ends, strict=True):
            window = (int(pulse + start), int(min(pulse + length, end)))
            if window[0] >= window[1]:
                raise ValueError(
                    f"The peak window of the pulse at {pulse / self.s_r_c:g} ms is "
                    "empty: it starts after it ends, after the next pulse or after "
                    "the end of the trace"
                )
            windows.append(window)
        return windows

    def _without_artifacts(self) -> np.ndarray:
        trace = self.data.copy()
        length = self._samples(self.artifact_window)
        if length > 0:
            for pulse in self._pulses:
                # The peak windows start after the artifact, inside the trace.
                ends = [pulse - 1, pulse + length]
                index = np.arange(pulse, pulse + length)
                trace[index] = np.interp(index, ends, trace[ends])
        return trace

    def _fit_start(self, y: np.ndarray, amplitude: float) -> int:
        below = np.flatnonzero(y < _FIT_START * amplitude)
        return int(below[0]) if below.size else 0

    def _extrapolate(self, peak: int, pulse: int) -> np.ndarray | float:
        """Decay from ``peak``, continued from ``pulse`` to the end of the trace."""
        y = self._trace[peak:pulse]
        level = float(np.mean(y[-max(self._samples(2.0), 1) :]))
        top = float(y[0])
        if level > _MIN_DECAY * top:
            return level
        start = self._fit_start(y, top)
        y = y[start:]
        x = np.arange(y.size) / self.s_r_c
        decayed = np.flatnonzero(y < y[0] / np.e)
        two = decayed.size > 0 and y.size >= _MIN_TAUS * decayed[0]
        # The best continuation can be slower than what is resolved here.
        longest = 20 * float(x[-1]) if two else None
        fit = fit_psc_decay(x, y, 2, self.noise, longest) if two else None
        if fit is None:
            fit = fit_psc_decay(x, y, 1, self.noise)
        if fit is None:
            return level
        after = np.arange(pulse, self._trace.size) - (peak + start)
        return fit.predict(after / self.s_r_c)

    def _measure(self, number: int) -> EvokedResponse:
        pulse, end = int(self._pulses[number]), int(self._ends[number])
        response = self._trace - self._tail
        start, stop = self._windows[number]
        peak, amplitude = find_peak_window(
            response, "positive", start, stop, self.peak_statistic
        )
        peak = int(peak)
        if self.peak_statistic == "max":
            half = self._samples(self.peak_average / 2)
            around = response[max(peak - half, start) : min(peak + half + 1, stop)]
            amplitude = np.mean(around)
        amplitude = float(amplitude)
        failure = bool(amplitude <= self.failure_threshold * self.noise)

        charge_end = min(pulse + self._charge_samples(), end)
        y = response[pulse:charge_end]
        charge = charge_transfer(np.arange(y.size) / self.s_r_c, y, "trapezoid")
        measured = EvokedResponse(
            pulse_index=pulse,
            end_index=end,
            peak_index=peak,
            amplitude=amplitude,
            tail=float(self._tail[peak]),
            failure=failure,
            charge=float(charge),
        )
        if failure:
            return measured
        return replace(
            measured,
            **self._rise(response, pulse, peak, amplitude),
            **self._decay(response[peak:end], peak, amplitude),
        )

    def _charge_samples(self) -> int:
        if self.charge_window is not None:
            return self._samples(self.charge_window)
        if self._pulses.size > 1:
            return int(np.diff(self._pulses).min())
        return self.data.size

    def _rise(
        self, response: np.ndarray, pulse: int, peak: int, amplitude: float
    ) -> dict[str, Any]:
        """Rise between the last 20 and 80 % crossings before the peak.

        Nothing is returned when the artifact window hides a part of it.
        """
        hidden = self._samples(self.artifact_window)
        y = response[pulse + hidden : peak + 1]
        crossings = []
        for fraction in (0.8, 0.2):
            below = np.flatnonzero(y < fraction * amplitude)
            if below.size == 0 or below[-1] + 1 >= y.size:
                return {}
            i = below[-1]
            crossings.append(i + (fraction * amplitude - y[i]) / (y[i + 1] - y[i]))
            y = y[: i + 2]
        high, low = crossings
        if high <= low:
            return {}
        onset = hidden + low - (high - low) / 3
        return {
            "onset_index": pulse + onset,
            "latency": onset / self.s_r_c,
            "rise_time": (high - low) / self.s_r_c,
            "rise_rate": 0.6 * amplitude / (high - low) * self.s_r_c,
        }

    def _decay(self, y: np.ndarray, peak: int, amplitude: float) -> dict[str, Any]:
        output: dict[str, Any] = {}
        below = np.flatnonzero(y < amplitude / np.e)
        end = y.size
        if below.size and below[0] > 0:
            i = below[0]
            tau = i - 1 + (y[i - 1] - amplitude / np.e) / (y[i - 1] - y[i])
            output["est_tau"] = tau / self.s_r_c
            # Later there is only noise and drift left to fit. A second, slower
            # component needs more time.
            taus = 10 if self.curve_fit_decay == 1 else 30
            end = min(end, int(taus * tau) + 1)
        if self.curve_fit_decay == 0:
            return output
        start = self._fit_start(y, amplitude)
        x = np.arange(end - start) / self.s_r_c
        fit = fit_psc_decay(x, y[start:end], self.curve_fit_decay, self.noise)
        if fit is not None:
            output["decay_fit"] = fit
            output["decay_start"] = peak + start
            output["decay_end"] = peak + end
            output["decay_r2"] = float(fit._r_squared(x, y[start:end]))
        return output
