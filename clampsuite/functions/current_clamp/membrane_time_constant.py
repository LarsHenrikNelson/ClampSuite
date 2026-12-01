import numpy as np


def membrane_time_constant_min(
    array: np.ndarray,
    pulse_start: int = 3000,
):
    """Sample index at which the hyperpolarizing pulse response first
    crosses 1 - 1/e of its final depth, returned as an absolute array
    index (relative to the start of ``array``)."""
    voltages = array - array[:pulse_start].mean()
    threshold1 = voltages[pulse_start:].min() * (1 - 1 / np.exp(1))
    min_val = voltages[pulse_start:].argmin() + pulse_start
    tau = np.where(voltages[pulse_start:min_val] < threshold1)[0][0]
    return tau + pulse_start


def membrane_time_constant_deltav(
    array: np.ndarray,
    deltav: float,
    pulse_start: int = 3000,
):
    """Same as :func:`membrane_time_constant_min` but the crossing level
    is derived from the supplied steady-state deflection ``deltav``
    instead of the response minimum. Returns an absolute array index."""
    voltages = array - array[:pulse_start].mean()
    threshold2 = deltav * (1 - 1 / np.exp(1))
    min_val = voltages[pulse_start:].argmin() + pulse_start
    tau = np.where(voltages[pulse_start:min_val] < threshold2)[0][0]
    return tau + pulse_start
