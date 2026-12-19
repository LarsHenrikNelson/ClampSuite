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
    rectify: bool = False,
) -> IVCurveOutput:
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
        # Empty selection: return the all-NaN fit instead of letting scipy
        # decide. Its empty-input behavior changed across versions (scipy
        # < 1.16 raises ValueError; scipy >= 1.16 emits SmallSampleWarning
        # and returns NaN), while fit_iv's documented contract is an
        # all-NaN output rather than an exception.
        return IVCurveOutput(np.nan, np.nan, np.nan)
    if rectify:
        current = np.abs(current)
        voltage = np.abs(voltage)
    reg = linregress(x=current, y=voltage)
    mem_res = reg.slope * 1000
    return IVCurveOutput(mem_res, reg.slope, reg.intercept)
