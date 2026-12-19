import numpy as np

from ..curve_fit import DExpDecay, SExpDecay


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


def membrane_time_constant_fit(
    array: np.ndarray,
    pulse_start: int,
    fit_end: int,
    s_r_c: float,
    tau0_samples: float,
    double: bool = False,
):
    """Fit an exponential to the hyperpolarizing charging transient.

    The fitted ``tau`` (in ms; the x grid is ``samples / s_r_c``) is the
    curve-fit estimate of the membrane time constant, complementing the
    ``membrane_time_constant_min``/``_deltav`` crossing estimates. The
    window must end at (or before) the peak deflection: on sagging
    responses a single exponential across the whole pulse degenerates
    because the sag recovery curls the trace back up inside the window.

    Args:
        array: Acquisition voltage array.
        pulse_start: First sample of the hyperpolarizing pulse.
        fit_end: Exclusive end of the fit window in samples; the analysis
            tier passes the peak-deflection index (``sag_index``).
        s_r_c: Sample-rate conversion in samples per ms; sets the x-grid
            units and therefore the unit of the fitted ``tau``.
        tau0_samples: Initial tau guess in samples, typically the
            ``membrane_time_constant_min`` estimate. Guesses at or before
            the onset sample are clamped to one sample and guesses beyond
            the window to the window length, so the seed always lies
            inside scipy's tau bounds.
        double: Fit a double exponential (``DExpDecay``, fast and slow
            components) instead of a single exponential.

    Returns:
        The ``SExpDecay``/``DExpDecay`` fit object. Check ``_fit_success``
        before using the parameters or predicting; a failed fit keeps the
        all-NaN parameter namedtuple (and windows too short to fit return
        the unfitted object directly).
    """
    fit_object: SExpDecay | DExpDecay = DExpDecay() if double else SExpDecay()
    y = array[pulse_start:fit_end]
    if y.size < 2:
        # Too short to fit: return the unfitted object so the caller sees
        # the standard failed-fit contract instead of an IndexError.
        return fit_object
    x = np.arange(y.size) / s_r_c
    tau0_ms = min(max(tau0_samples, 1.0), x[-1] * s_r_c) / s_r_c
    amplitude = y[0] - y[-1]
    if double:
        p0 = (amplitude / 2.0, amplitude / 2.0, tau0_ms, 0.5, y[-1])
    else:
        p0 = (amplitude, tau0_ms, y[-1])
    fit_object.fit(x, y, p0=p0)
    return fit_object
