"""Steps shared by the analyses of evoked responses (PSC and LFP)."""

from collections.abc import Sequence

import numpy as np


def pulse_indices(
    pulse_starts: Sequence[float] | np.ndarray, s_r_c: float, size: int
) -> np.ndarray:
    """Pulse starts in samples.

    Args:
        pulse_starts: Start of every pulse in ms.
        s_r_c: Samples per ms.
        size: Length of the trace in samples.

    Raises:
        ValueError: If there are no pulses, if they do not increase, or if they are
            outside the trace or leave no baseline before the first.
    """
    starts = np.asarray(pulse_starts, dtype=float)
    if starts.ndim != 1 or starts.size == 0:
        raise ValueError("At least one pulse start is needed")
    pulses = np.round(starts * s_r_c).astype(int)
    if np.any(np.diff(pulses) <= 0):
        raise ValueError("Pulse starts must increase")
    if pulses[0] < 2 or pulses[-1] >= size:
        raise ValueError(
            "Pulses must start inside the trace, with a baseline before the first"
        )
    return pulses


def baseline_and_noise(baseline: np.ndarray) -> tuple[float, float]:
    """Mean and noise SD of a baseline.

    The SD comes from the median absolute deviation, which ignores spontaneous
    events in the baseline.
    """
    deviation = np.abs(baseline - np.median(baseline))
    return float(np.mean(baseline)), float(1.4826 * np.median(deviation))


def remove_artifacts(data: np.ndarray, pulses: np.ndarray, length: int) -> np.ndarray:
    """Copy of the trace with a line in the ``length`` samples after every pulse."""
    trace = data.copy()
    if length > 0:
        for pulse in pulses:
            ends = [pulse - 1, min(pulse + length, trace.size - 1)]
            index = np.arange(pulse, ends[1])
            trace[index] = np.interp(index, ends, trace[ends])
    return trace
