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
    s_r_c = sample_rate / 1000
    temp = y[int(start * s_r_c) : int(end * s_r_c)]
    x = np.arange(temp.size) / s_r_c

    # Detect whether acquisition is positive or negative
    if direction is None:
        direction = _detect_pos_neg(y)

    # Must provide bounds otherwise curve_fit throws an error
    if direction == "positive":
        lower_bounds = (0.0, 0.0, 0.0, 0.0)
        peak_point = y.argmax()
        upper_bounds = (
            y[peak_point] * 2,
            peak_point / s_r_c,
            float(temp.size / s_r_c),
            np.inf,
        )
    else:
        peak_point = y.argmin()
        lower_bounds = (y[peak_point] * 2, 0.0, 0.0, 0.0)
        upper_bounds = (
            0.0,
            peak_point / s_r_c,
            float(temp.size / s_r_c),
            np.inf,
        )

    popt, _ = optimize.curve_fit(
        psc_sexp,
        x,
        temp,
        bounds=[lower_bounds, upper_bounds],
        ftol=0.0002,
    )
    return popt
