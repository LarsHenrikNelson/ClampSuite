from collections.abc import Callable
from typing import Literal, TypeAlias

import numpy as np
from scipy import signal

THRESHOLD_KEYS = ["threshold_index", "threshold_mv"]


def third_derivative(
    derivatives: dict[str, np.ndarray], start: int, end: int, fs: float, **kwargs
):
    dddv = -derivatives["dddv"][start:end]
    curr = int(np.argmax(dddv))
    step = max(1, int(fs / 10000))
    while curr > step and (dddv[curr] - dddv[curr - step]) > 0:
        curr -= 1
    return start + curr


def max_curvature(derivatives: dict[str, np.ndarray], start: int, end: int, **kwargs):
    dv = derivatives["dv"][start:end]
    v = derivatives["v"][start:end]
    peak = np.argmax(-1 * (dv / v))
    peak = peak - 2 + start
    return peak


def method_vii(derivatives: dict[str, np.ndarray], start: int, end: int, **kwargs):
    # Method VII threshold: the curvature of the voltage trajectory,
    # d2V/dt2 / (1 + (dV/dt)^2)^(3/2). The normalizing factor used to read
    # the second derivative as well — a copy-paste slip that fed ddv in
    # place of dv (BUG-38) and discarded the velocity normalization.
    ddv = derivatives["ddv"][start:end]
    dv = derivatives["dv"][start:end]
    method_vii = ddv * (1 + dv**2) ** (-3 / 2)
    peak = np.argmax(method_vii) + start
    return peak


def method_ii(derivatives: dict[str, np.ndarray], start: int, end: int, **kwargs):
    dddv = derivatives["dddv"][start:end]
    ddv = derivatives["ddv"][start:end]
    dv = derivatives["dv"][start:end]
    # Mask the 0/0 samples (dv == 0) so the argmax only sees valid
    # curvature values. The previous mask was inverted (dv != 0), which
    # hid the valid samples and left NaN in .data at the first flat
    # sample, where .data.argmax() then degenerated to.
    temp = (dddv * dv - ddv**2) / (np.ma.array(dv**3, mask=dv == 0))
    peak = np.argmax(temp) + start
    return peak


def first_derivative(
    derivatives: dict[str, np.ndarray], start: int, end: int, fs: float, **kwargs
):
    dv = derivatives["dv"][start:end]

    peak_idx = np.argmax(dv)
    gate_10pct = dv[peak_idx] * 0.10

    # Stage 2: Backtrack from peak until velocity drops below 10% gate
    below_gate = np.where(dv[:peak_idx] <= gate_10pct)[0]
    curr = below_gate[-1] if len(below_gate) > 0 else 0

    # Stage 3: Backtrack down the remaining foot until slope stops decreasing
    step = max(1, int(fs / 10000))

    while curr > step and (dv[curr] - dv[curr - step]) > 0:
        curr -= 1

    return start + curr


def second_derivative(
    derivatives: dict[str, np.ndarray], start: int, end: int, fs: float, **kwargs
):
    ddv = derivatives["ddv"][start:end]
    curr = int(np.argmax(ddv))
    step = max(1, int(fs / 10000))
    while curr > step and (ddv[curr] - ddv[curr - step]) > 0:
        curr -= 1
    return start + curr


def piecewise_threshold(
    derivatives: dict[str, np.ndarray], start: int, end: int, **kwargs
) -> float:
    """
    Finds spike threshold by calculating the analytical intersection
    of the <10% baseline fit and 10-90% upstroke fit on dV/dt.

    Returns a float representing the sub-sample threshold index.
    Falls back to the last sample below 10% of the peak dV/dt when the lines
    are parallel or cross outside the window start to dV/dt peak range.
    """
    dv_seg = derivatives["dv"][start:end]
    peak_idx = np.argmax(dv_seg)
    peak_val = dv_seg[peak_idx]

    val_5 = peak_val * 0.05
    val_10 = peak_val * 0.10
    val_90 = peak_val * 0.90

    idx_5_matches = np.where(dv_seg <= val_5)[0]
    if len(idx_5_matches) == 0:
        return float(start)

    # Locate index boundaries on the upstroke
    idx_10_matches = np.where(dv_seg[:peak_idx] <= val_10)[0]
    if len(idx_10_matches) == 0:
        return float(start + peak_idx)
    idx_10 = idx_10_matches[-1]

    idx_90_matches = np.where(dv_seg[:peak_idx] >= val_90)[0]
    idx_90 = idx_90_matches[0] if len(idx_90_matches) > 0 else peak_idx

    # 1. Fit Line 1: Subthreshold Baseline (<10% peak dV/dt)
    x1 = np.arange(0, idx_10 + 1)
    y1 = dv_seg[: idx_10 + 1]
    if len(x1) < 2:
        return float(start + idx_10)
    m1, c1 = np.polyfit(x1, y1, 1)

    # 2. Fit Line 2: Linear Upstroke (10% to 90% peak dV/dt)
    x2 = np.arange(idx_10, idx_90 + 1)
    y2 = dv_seg[idx_10 : idx_90 + 1]
    if len(x2) < 2:
        return float(start + idx_10)
    m2, c2 = np.polyfit(x2, y2, 1)

    # 3. Solve analytical intersection: m1*x + c1 = m2*x + c2
    if abs(m2 - m1) < 1e-6:
        return float(start + idx_10)

    x_intersect = (c1 - c2) / (m2 - m1)
    # Similar slopes can put the crossing before the window or past the
    # upstroke, where it is not a threshold.
    if not 0 <= x_intersect <= peak_idx:
        return float(start + idx_10)

    return float(start + x_intersect)


def legacy(derivatives: dict[str, np.ndarray], start: int, end: int, **kwargs):
    # While many papers use a single threshold to find the threshold
    # potential this does not work if you want to analyze both
    # interneurons and other neuron types. I have created a shifting
    # threshold based on where the maximum velocity occurs of the first
    # spike occurs.
    dv = derivatives["dv"][start:end]
    peak_dv, _ = signal.find_peaks(dv, height=6)
    if peak_dv.size and peak_dv[0] < 2:
        # A velocity peak this early leaves fewer than the two samples
        # ``np.gradient`` needs for the acceleration gate; use the
        # voltage-minimum fallback directly (the IndexError branch below).
        return np.argmin(dv[: peak_dv[0]]) + start
    try:
        peak = (np.argwhere(np.gradient(dv[: peak_dv[0]]) < (0.3))[0] + start)[-1]
    except IndexError:
        # No sample below the 0.3 acceleration gate before the velocity
        # peak: fall back to the most negative voltage before it. With
        # no dV/dt peak above the height gate at all, peak_dv[0] raises
        # IndexError here again, which Spike.find_threshold translates
        # into its first_derivative fallback.
        peak = np.argmin(dv[: peak_dv[0]]) + start
    return peak


def derivative_threshold(
    derivatives: dict[str, np.ndarray],
    start: int,
    end: int,
    fs: float,
    threshold_value: float = 5.0,
    **kwargs,
):
    """Allen-Institute-style threshold: the last sample before dV/dt first
    exceeds ``threshold_value``.

    ``threshold_value`` is a dV/dt criterion in **mV/ms** (the analysis
    tier passes 5% of the mean maximum spike velocity); ``fs`` converts it
    to the mV/sample units of the stored derivative. The criterion used to
    be compared against the mV/sample derivative directly — an fs/1000
    unit mismatch that made it ~10x too steep at 10 kHz (BUG-38).
    """
    dv = derivatives["dv"][start:end]
    criterion = threshold_value / (fs / 1000)
    peak = np.argwhere(dv > criterion)[0][0] + start - 1
    return peak


def percentage_threshold(
    derivatives: dict[str, np.ndarray],
    start: int,
    end: int,
    **kwargs,
):
    dv = derivatives["dv"][start:end]
    peak = np.where(dv > dv.max() * 0.05)[0][0] - 1
    return peak


ThresholdFunctions: dict[str, Callable] = {
    "third_derivative": third_derivative,
    "max_curvature": max_curvature,
    "method_vii": method_vii,
    "method_ii": method_ii,
    "first_derivative": first_derivative,
    "second_derivative": second_derivative,
    "legacy": legacy,
    "allen_institute": derivative_threshold,
    "percentage": percentage_threshold,
    "piecewise": piecewise_threshold,
}

ThresholdType: TypeAlias = Literal[
    "third_derivative",
    "max_curvature",
    "method_vii",
    "method_ii",
    "first_derivative",
    "second_derivative",
    "legacy",
    "allen_institute",
    "percentage",
    "piecewise",
]
