from typing import Literal, TypedDict

import numpy as np
from scipy import signal

from .curve_fit.psc_fit import _detect_pos_neg, _fit_psc, psc_sexp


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
            pulse-to-pulse gap)
        sample_rate (float, int): sample rate
        direction (Literal["positive", "negative"] | None, optional):
            event polarity; auto-detected from the trace when None

    Returns:
        list[CurveFitDataSExp]: one amplitude/rise_tau/decay_tau/
        rise_power record per pulse.

    .. caution::
       Requires at least two pulse starts: with a single pulse the
       internal ``np.max(np.diff(pulse_starts))`` raises ``ValueError:
       zero-size array to reduction operation maximum which has no
       identity``.
    """
    y = y.copy()
    s_r_c = sample_rate / 1000
    pulse_ends = pulse_starts[1:]
    pulse_starts = np.array(pulse_starts) + offset
    m = np.max(np.diff(pulse_starts))
    pulse_ends = np.r_[pulse_ends, pulse_ends[-1] + m]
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


class EvokedPSC:
    """Unimplemented stub for the evoked-PSC analysis class.

    The analysis tier's evoked-PSC classes (``analysis/evoked/**``) are
    registered stubs as well; this class is kept as the future home for
    the functions-tier side of that analysis.  Only the constructor is
    meaningful today; ``analyze`` is a no-op placeholder.
    """

    def __init__(
        self,
        data: np.ndarray,
        sample_rate: float,
        pulse_starts: list[float],
        start: float | None = None,
        end: float | None = None,
    ):
        self.data = data
        self.sample_rate = sample_rate
        self.pulse_starts = pulse_starts
        self.start = start
        self.end = end

    def analyze(self) -> None:
        """Placeholder; the evoked-PSC analysis is not implemented yet."""
        return None
