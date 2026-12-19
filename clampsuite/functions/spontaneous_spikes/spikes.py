import numpy as np
from scipy import signal, stats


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
    spikes = []
    new_peaks = []
    med = float(np.median(-acquisition))
    mad = float(stats.median_abs_deviation(-acquisition))
    height = mad * threshold + med
    min_amplitude = mad * threshold * prominence
    peaks, _ = signal.find_peaks(
        -acquisition, height=height, width=min_width * fs / 1000
    )
    start = int(start * (fs / 1000))
    end = int(end * (fs / 1000))
    for i in peaks:
        if i > start and (i + end) < acquisition.size:
            spk = acquisition[i - start : i + end]
            mx, mn = np.argmax(spk), np.argmin(spk)
            if (
                mn < mx
                and (mx - mn) < (end + start)
                and (spk[mx] - spk[mn]) > min_amplitude
                and mn > 0
                and mx < (start + end - 1)
                and mx > 0
            ):
                spikes.append(spk)
                new_peaks.append(i)
    if len(new_peaks) == 0:
        return np.empty(0), np.empty(0)
    return np.array(new_peaks), np.array(spikes)
