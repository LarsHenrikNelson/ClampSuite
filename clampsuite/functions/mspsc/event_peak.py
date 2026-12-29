import numpy as np
from scipy import signal


def find_peak(event_array: np.ndarray, fs: float, adjust_pos: int) -> int | float:
    """Find the peak of an event.

    Heights are measured from the event's own pre-peak level, so a constant
    offset (holding current) does not change the result.

    Args:
        event_array: Event window, oriented negative-going (the caller applies
            ``invert``).
        fs: Sample rate in Hz.
        adjust_pos: Peaks at or before this sample are ignored.

    Returns:
        The window-relative index of the peak, or -1 when there is none.
    """
    s_r_c = fs / 1000
    peaks, _ = signal.find_peaks(
        -1 * event_array,
        prominence=4,
        width=0.4 * s_r_c,
        distance=int(3 * s_r_c),
    )
    peaks = peaks[peaks > adjust_pos]
    if len(peaks) == 0:
        peaks = signal.argrelextrema(
            event_array, comparator=np.less, order=int(3 * s_r_c)
        )[0]
        peaks = peaks[peaks > adjust_pos]
    if len(peaks) == 0:
        return -1
    return _peak_corr(event_array, peaks[0], s_r_c)


def _peak_corr(event_array: np.ndarray, peak_index: int, s_r_c: float) -> int:
    """Move the peak to the first minimum in the preceding 4 ms that reaches
    more than 85% of its height above the highest pre-peak point."""
    minima = signal.argrelextrema(
        event_array[:peak_index],
        comparator=np.less,
        order=int(0.4 * s_r_c),
    )[0]
    minima = minima[minima > peak_index - 4 * s_r_c]
    if len(minima) == 0:
        return peak_index
    heights = event_array[:peak_index].max() - event_array
    minima = minima[heights[minima] > 0.85 * heights[peak_index]]
    return minima[0] if len(minima) > 0 else peak_index
