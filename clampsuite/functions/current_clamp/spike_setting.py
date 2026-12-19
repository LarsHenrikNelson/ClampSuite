import numpy as np


def dynamic_baseline_start(
    v: np.ndarray, start_index: int, peak_index: int, min_window_samples: int = 0
) -> int:
    """
    Finds the start of the subthreshold charging phase between two spikes.

    The window starts one sample after the inter-spike voltage minimum —
    the point where the previous spike's AHP stops repolarizing and the
    charging phase toward the next spike begins. The previous
    implementation searched for the last ``dV/dt <= 0`` sample instead,
    but on raw (unfiltered) recordings noise zero-crossings in ``dV/dt``
    occur along the whole charging ramp, so the "last" one sat at the foot
    of the next spike's upstroke: the window began at the threshold
    itself, leaving no pre-threshold samples (spike thresholds were
    computed without their charging context and ``prespike_velocity``
    degenerated or crashed on 1-sample windows; BUG-37). The voltage
    minimum is immune to that noise.

    ``min_window_samples`` keeps a minimum number of pre-peak samples for
    very short (fused-burst) inter-spike intervals by extending the window
    start back into the previous spike's AHP; ``0`` (default) disables the
    extension. The start never precedes ``start_index + 1`` (the sample
    after the previous peak) and is clamped to ``peak_index - 2`` so the
    pre-peak window always keeps the two samples ``np.gradient`` needs.
    """
    start_idx = start_index + int(np.argmin(v[start_index:peak_index])) + 1
    if min_window_samples > 0:
        start_idx = min(start_idx, peak_index - min_window_samples)
    start_idx = max(start_idx, start_index + 1)
    return min(start_idx, peak_index - 2)
