from typing import Literal

import numpy as np
from scipy import optimize

from .utilities import _detect_pos_neg


def psc_sexp(
    x: np.ndarray,
    amplitude: int | float = -20,
    rise_tau: int | float = 3,
    decay_tau: int | float = 50,
    risepower: int | float = 0.5,
):
    Aprime = (decay_tau / rise_tau) ** (rise_tau / (rise_tau - decay_tau))
    y = (
        amplitude
        / Aprime
        * ((1 - (np.exp(-x / rise_tau))) ** risepower * np.exp(-x / decay_tau))
    )
    return y


def _fit_psc(
    y: np.ndarray,
    start: float,
    end: float,
    sample_rate: float,
    direction: Literal["positive", "negative"] | None = None,
):
    """Fit ``psc_sexp`` to the trace between ``start`` and ``end`` (ms).

    The trace must have a baseline of zero and the event must start at ``start``.

    Returns:
        np.ndarray: amplitude, rise_tau, decay_tau (ms) and rise power.
    """
    s_r_c = sample_rate / 1000
    temp = y[int(start * s_r_c) : int(end * s_r_c)]
    x = np.arange(temp.size) / s_r_c
    length = temp.size / s_r_c

    # Detect whether acquisition is positive or negative
    if direction is None:
        direction = _detect_pos_neg(y)
    sign = 1 if direction == "positive" else -1

    # Everything is measured inside the fit window, so the result does not depend
    # on where the event is in the recording.
    event = temp * sign
    peak_index = int(event.argmax())
    peak = event[peak_index]
    if peak <= 0:
        raise ValueError(f"No {direction} event between {start} and {end} ms")
    decayed = np.flatnonzero(event[peak_index:] < peak / np.e)
    decay_tau = decayed[0] / s_r_c if decayed.size else length / 2
    rise_tau = max(peak_index, 1) / s_r_c / 2

    popt, _ = optimize.curve_fit(
        lambda x, amplitude, *params: psc_sexp(x, sign * amplitude, *params),
        x,
        temp,
        p0=(peak * 1.2, rise_tau, decay_tau, 0.5),
        bounds=((0.0, 0.0, 0.0, 0.0), (peak * 2, length, length, np.inf)),
        ftol=1e-6,
        x_scale="jac",
    )
    popt[0] *= sign
    return popt
