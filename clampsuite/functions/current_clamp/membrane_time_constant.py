import numpy as np


def membrane_time_constant_min(
    array: np.ndarray,
    pulse_start: int = 3000,
):
    """Estimated membrane time constant in samples after ``pulse_start``:
    the first sample whose deflection exceeds ``1 - 1/e`` of the
    response's final depth. The analysis tier stores the value under
    ``mem_tau_*_index`` and ``data()`` converts it to ms, so the produced
    column holds the tau itself (owner decision 2026-12-11, superseding
    the C8a absolute-index semantics)."""
    voltages = array - array[:pulse_start].mean()
    threshold1 = voltages[pulse_start:].min() * (1 - 1 / np.exp(1))
    min_val = voltages[pulse_start:].argmin() + pulse_start
    tau = np.where(voltages[pulse_start:min_val] < threshold1)[0][0]
    return tau


def membrane_time_constant_deltav(
    array: np.ndarray,
    deltav: float,
    pulse_start: int = 3000,
):
    """Same as :func:`membrane_time_constant_min` but the crossing level
    is derived from the supplied steady-state deflection ``deltav`` instead
    of the response minimum. Returns the tau in samples after
    ``pulse_start``."""
    voltages = array - array[:pulse_start].mean()
    threshold2 = deltav * (1 - 1 / np.exp(1))
    min_val = voltages[pulse_start:].argmin() + pulse_start
    tau = np.where(voltages[pulse_start:min_val] < threshold2)[0][0]
    return tau
