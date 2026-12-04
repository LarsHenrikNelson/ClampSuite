import numpy as np


def dynamic_baseline_start(v: np.ndarray, start_index: int, peak_index: int) -> int:
    """
    Finds the start of the subthreshold charging phase between two spikes.
    Looks for the point where dV/dt recovers from negative repolarization (AHP)
    to positive values (dV/dt >= 0).

    For a fused (non-repolarizing) inter-spike interval the dV/dt stays <= 0
    through the last sample, which would place the window start on the peak
    itself; the return value is therefore clamped to ``peak_index - 2`` so the
    pre-peak window always keeps the two samples ``np.gradient`` needs.
    """
    dv = np.gradient(v[start_index:peak_index])

    # Find where dV/dt crosses >= 0 after the AHP trough
    # (search backward from the current spike peak)
    neg_or_zero = np.where(dv <= 0)[0]

    if len(neg_or_zero) > 0:
        # Start immediately after the last negative/zero dV/dt sample before the spike
        start_idx = start_index + neg_or_zero[-1] + 1
    else:
        # Fallback for extreme high-frequency firing: use the last 33% of the ISI
        isi_len = peak_index - start_index
        start_idx = peak_index - int(isi_len * 0.33)

    return min(start_idx, peak_index - 2)
