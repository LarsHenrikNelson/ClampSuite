from dataclasses import dataclass

import numpy as np
from scipy import stats

ANALYSIS_VARIABLES = ["width_index", "maximum_index", "maximum_pa", "minimum_pa"]


@dataclass
class Presence:
    presence_ratio: float
    reg_slope: float
    reg_pvalue: float
    modulation_index: float


def modulation_index(binned_data: np.ndarray) -> float:
    """Normalized entropy deficit of binned spike counts.

    0 when the spikes are spread evenly over the bins, 1 when they all fall in one
    bin. Empty bins contribute nothing to the entropy (``0 * log(0) = 0``).

    Args:
        binned_data: Spike count per bin (at least two bins).

    Returns:
        float: Modulation index; NaN when there are no spikes.
    """
    total = binned_data.sum()
    if total == 0:
        return np.nan
    normalized = binned_data[binned_data > 0] / total
    max_entropy = np.log(len(binned_data))
    entropy = -np.sum(normalized * np.log(normalized))
    return float((max_entropy - entropy) / max_entropy)


def presence(
    spike_times: np.ndarray,
    min_time: float | None = None,
    max_time: float | None = None,
    nbins: int = 10,
) -> Presence:
    """Modified version of the Allen Institute's spike presence ratio.

    The recording is split into ``nbins`` equal bins. Besides the fraction of bins
    containing a spike, a regression of the spike counts against the bin number
    tests for a trend (a stable recording has a slope close to zero) and the
    modulation index measures how unevenly the spikes are spread.

    Args:
        spike_times: Spike times, in the same unit as ``min_time``/``max_time``.
        min_time: Start of the recording. Defaults to ``min(spike_times)`` if None.
        max_time: End of the recording. Defaults to ``max(spike_times)`` if None.
        nbins: Number of bins. Must be more than 2; fewer gives all-NaN output.
            Defaults to 10.

    Returns:
        Presence: Presence ratio, regression slope and p-value of the binned
            counts, and modulation index. All NaN when there are no spikes.
    """
    if len(spike_times) == 0:
        return Presence(
            presence_ratio=np.nan,
            reg_slope=np.nan,
            reg_pvalue=np.nan,
            modulation_index=np.nan,
        )
    if min_time is None:
        min_time = min(spike_times)
    if max_time is None:
        max_time = max(spike_times)
    if nbins > 2:
        bins = np.linspace(min_time, max_time, num=nbins + 1)
        h, _ = np.histogram(spike_times, bins=bins)
        reg_out = stats.linregress(np.arange(h.size), h)
        output = Presence(
            presence_ratio=int(np.sum(h > 0)) / nbins,
            reg_slope=reg_out.slope,
            reg_pvalue=reg_out.pvalue,
            modulation_index=modulation_index(h),
        )
    else:
        output = Presence(
            presence_ratio=np.nan,
            reg_slope=np.nan,
            reg_pvalue=np.nan,
            modulation_index=np.nan,
        )
    return output


@dataclass
class WaveformFeatures:
    maximum_index: np.ndarray
    minimum_pa: np.ndarray
    maximum_pa: np.ndarray
    width_index: np.ndarray


def waveform_features(waveforms: np.ndarray) -> WaveformFeatures:
    amn = np.argmin(waveforms, axis=1)
    amx = np.argmax(waveforms, axis=1)
    rows = np.arange(amn.size)
    mn = waveforms[rows, amn]
    mx = waveforms[rows, amx]
    width = amx - amn
    return WaveformFeatures(amx, mn, mx, width)
