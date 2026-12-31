from typing import NamedTuple

import numpy as np
from scipy.stats import linregress


class IVCurveOutput(NamedTuple):
    membrane_resistance: float
    slope: float
    intercept: float


def linear(x, slope, intercept):
    return slope * x + intercept


def fit_iv(
    current,
    voltage,
    start: float | None = None,
    end: float | None = None,
) -> IVCurveOutput:
    """Fit a line to voltage (mV) against current (pA).

    Points without a voltage or current (NaN) are left out.

    Args:
        current: Currents in pA.
        voltage: Voltages in mV.
        start: Lowest current to include. ``None`` for no limit.
        end: Highest current to include. ``None`` for no limit.

    Returns:
        IVCurveOutput: Membrane resistance (MOhm), slope and intercept. All are NaN
        without data. A single current, repeated or not, has no slope; the
        intercept is then the mean voltage if that current is 0 pA, and NaN
        otherwise.
    """
    current, voltage = np.asarray(current), np.asarray(voltage)
    valid = ~(np.isnan(current) | np.isnan(voltage))
    current, voltage = current[valid], voltage[valid]
    if len(current) == 0:
        # Empty input (e.g. an epoch where every acquisition spikes, so no
        # subthreshold rows reach the I-V fit): return the all-NaN fit
        # instead of crashing on the `min`/`max` reductions below. Same
        # contract as the empty-selection guard further down.
        return IVCurveOutput(np.nan, np.nan, np.nan)
    if start is None:
        start = current.min()
    if end is None:
        end = current.max()
    indices = (current >= start) & (current <= end)
    current = current[indices]
    voltage = voltage[indices]
    if current.size == 0:
        return IVCurveOutput(np.nan, np.nan, np.nan)
    if np.ptp(current) == 0:
        # scipy raises or returns NaN here. Least squares with a pseudo-inverse
        # (statsmodels) returns a slope, but it is arbitrary.
        intercept = float(np.mean(voltage)) if current[0] == 0 else np.nan
        return IVCurveOutput(np.nan, np.nan, intercept)
    reg = linregress(x=current, y=voltage)
    mem_res = reg.slope * 1000
    return IVCurveOutput(mem_res, reg.slope, reg.intercept)
