import numpy as np
from scipy import signal, stats


def has_full_window(
    spikes: np.ndarray, size: int, fs: float, start: float, end: float
) -> np.ndarray:
    """Whether each spike's waveform window fits inside a trace of ``size`` samples.

    Args:
        spikes: Trough indices.
        size: Length of the trace in samples.
        fs: Sample rate in Hz.
        start: Start of the waveform window, in ms before the trough.
        end: End of the waveform window, in ms after the trough.
    """
    before, after = int(start * (fs / 1000)), int(end * (fs / 1000))
    return (spikes > before) & (spikes + after < size)


def extract_waveforms(
    acquisition: np.ndarray, spikes: np.ndarray, fs: float, start: float, end: float
) -> np.ndarray:
    """Cuts a waveform window around every spike.

    Args:
        acquisition: Acquisition data.
        spikes: Trough indices; every window must fit (``has_full_window``).
        fs: Sample rate in Hz.
        start: Start of the waveform window, in ms before the trough.
        end: End of the waveform window, in ms after the trough.

    Returns:
        np.ndarray: One row per spike; an empty 1-D array when there are none.
    """
    if len(spikes) == 0:
        return np.empty(0)
    before, after = int(start * (fs / 1000)), int(end * (fs / 1000))
    return np.array([acquisition[i - before : i + after] for i in spikes])


def find_spikes(
    acquisition: np.ndarray,
    fs: float,
    threshold: float = 7.0,
    prominence: float = 2.0,
    start: float = 2.0,
    end: float = 3.0,
    min_width: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts spikes from loose-patch recordings.

    Spikes are negative-going troughs followed by a positive peak. Candidates are
    troughs that cross ``threshold`` median absolute deviations (MAD) below the
    median of the trace; a candidate is kept when its waveform's trough comes before
    its peak and its peak-to-peak amplitude exceeds ``prominence * threshold * MAD``.
    Both criteria are measured from the median, so the holding current does not
    change which spikes are found.

    Args:
        acquisition: Acquisition data.
        fs: Sample rate in Hz.
        threshold: Detection threshold in MADs below the median. The default is
            based on experimental data. Defaults to 7.0.
        prominence: Multiple of the detection threshold (``threshold * MAD``) that
            a spike's peak-to-peak amplitude must exceed. Defaults to 2.0.
        start: Start of the waveform window, in ms before the trough. Defaults to
            2.0.
        end: End of the waveform window, in ms after the trough. Defaults to 3.0.
        min_width: Minimum trough width in ms, measured at half its prominence.
            Defaults to 0.5.

    Returns:
        peaks, spikes: The trough indices of the spikes and their waveforms (one
        row per spike). Both are empty 1-D arrays when no spike is found.
    """
    med = float(np.median(-acquisition))
    mad = float(stats.median_abs_deviation(-acquisition))
    height = mad * threshold + med
    min_amplitude = mad * threshold * prominence
    peaks, _ = signal.find_peaks(
        -acquisition, height=height, width=min_width * fs / 1000
    )
    peaks = peaks[has_full_window(peaks, acquisition.size, fs, start, end)]
    waveforms = extract_waveforms(acquisition, peaks, fs, start, end)
    if len(peaks) > 0:
        trough, peak = waveforms.argmin(axis=1), waveforms.argmax(axis=1)
        keep = (
            (trough > 0)
            & (trough < peak)
            & (peak < waveforms.shape[1] - 1)
            & (np.ptp(waveforms, axis=1) > min_amplitude)
        )
        peaks, waveforms = peaks[keep], waveforms[keep]
    if len(peaks) == 0:
        return np.empty(0), np.empty(0)
    return peaks, waveforms
