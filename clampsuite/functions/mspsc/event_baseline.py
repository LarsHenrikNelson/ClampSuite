from typing import Literal

import numpy as np
from scipy import signal

BaselineMethods = Literal["slope_walk", "climb"]


def find_alt_baseline(event_array: np.ndarray, peak_index: int, fs: float) -> int:
    s_r_c = fs / 1000
    baselined_array = event_array - np.mean(event_array[: int(1 * s_r_c)])
    masked_array = baselined_array.copy()
    mask = np.argwhere(baselined_array <= 0)
    masked_array[mask] = 0
    peaks = signal.argrelmax(masked_array[0 : int(peak_index)], order=2)
    if len(peaks[0]) > 0:
        event_baseline = int(peaks[0][-1])
    else:
        event_baseline = int(np.argmax(masked_array[0 : int(peak_index)]))
    return event_baseline


def find_baseline(event_array: np.ndarray, peak_index: int, fs: float) -> int:
    """
    This functions finds the baseline of an event. The biggest issue with
    most methods that find the baseline is that they assume the baseline
    does not deviate from zero, however this is often not true is real
    life. This methods combines a slope finding method with a peak
    finding method.
    """
    s_r_c = fs / 1000
    if event_array[peak_index] > 0:
        event_array = event_array * -1
    baselined_array = event_array - np.max(event_array[:peak_index])
    event_peak_y = event_array[peak_index]
    search_start = np.argwhere(
        baselined_array[:peak_index] > 0.35 * event_peak_y
    ).flatten()
    if search_start.size > 0:
        slope = (event_array[search_start[-1]] - event_peak_y) / (
            peak_index - search_start[-1]
        )
        new_slope = slope + 1
        i = search_start[-1]
        while new_slope > slope and i > 0:
            slope = (event_array[i] - event_peak_y) / (peak_index - i)
            i -= 1
            new_slope = (event_array[i] - event_peak_y) / (peak_index - i)
        baseline_start = signal.argrelmax(
            baselined_array[int(i - 1 * s_r_c) : i + 2], order=2
        )[0]
        if baseline_start.size > 0:
            event_baseline = int(baseline_start[-1] + (i - 1 * s_r_c))
            if event_baseline < 0:
                event_baseline = 0
        else:
            event_baseline = int(baseline_start.size / 2 + (i - 1 * s_r_c))
            if event_baseline < 0:
                event_baseline = 0
    else:
        event_baseline = find_alt_baseline(event_array, peak_index, fs=fs)
    return event_baseline


def find_baseline_climb(
    event_array: np.ndarray,
    peak_index: int,
    fs: float,
    frac: float = 0.35,
    tol: float = 0.05,
) -> int:
    """Find the event baseline by climbing back up the rise to the pre-event top.

    1. Start at the last pre-peak sample still within ``frac`` of the
       amplitude from baseline (the ~35% point of the rise).
    2. Walk backward, tracking the highest point reached; keep climbing
       through wiggles and shoulders, and stop once the trace falls more
       than ``tol`` x amplitude below that highest point (a dip, a previous
       event's decaying tail, or the window start).
    3. Return the knee: the last sample between the top and the start
       point still within ``tol`` x amplitude of the top, so a flat
       pre-event stretch resolves to where the drop begins, not to its
       noisiest sample.

    Heights are measured from the peak (amplitude = highest pre-peak
    point minus the peak), so the holding current and its sign do not
    matter. ``event_array`` must be oriented negative-going (the caller
    applies ``invert``). ``fs`` is unused; it keeps the signature in line
    with ``find_baseline``.

    Returns the window-relative index, or 0 when no pre-peak sample is
    near baseline (e.g. the window starts inside the rise).
    """
    if peak_index <= 0:
        return 0
    rel = event_array[:peak_index] - event_array[peak_index]
    amplitude = rel.max()
    candidates = np.flatnonzero(rel > (1 - frac) * amplitude)
    if candidates.size == 0:
        return 0
    start = top = i = int(candidates[-1])
    margin = tol * amplitude
    while i > 0:
        i -= 1
        if rel[i] > rel[top]:
            top = i
        elif rel[i] < rel[top] - margin:
            break
    near_top = np.flatnonzero(rel[top : start + 1] >= rel[top] - margin)
    return top + int(near_top[-1])


def find_event_baseline(
    event_array: np.ndarray,
    peak_index: int,
    fs: float,
    method: BaselineMethods = "slope_walk",
) -> int:
    """Find an event baseline with the named method.

    ``"slope_walk"`` is the original ``find_baseline``; ``"climb"`` is
    ``find_baseline_climb``.
    """
    if method == "slope_walk":
        return find_baseline(event_array, peak_index, fs)
    if method == "climb":
        return find_baseline_climb(event_array, peak_index, fs)
    raise ValueError(
        f"Unknown baseline method {method!r}; use 'slope_walk' or 'climb'."
    )
