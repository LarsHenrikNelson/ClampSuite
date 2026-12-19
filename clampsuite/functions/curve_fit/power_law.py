from typing import NamedTuple

import numpy as np

from .curve_fit_base import CurveFitBase


class PowerLawFit(NamedTuple):
    amplitude: float = np.nan
    shift: float = np.nan
    alpha: float = np.nan
    offset: float = np.nan


class PowerLaw(CurveFitBase):
    """Power law model ``amplitude * (x + shift) ** -alpha + offset``.

    The sign of the data trend selects the bounds: decreasing data fits a
    positive amplitude (``[0, inf]``) and increasing data a negative one
    (``[-inf, 0]``). ``shift`` stays within ``[1e-5, max(x) / 2]`` so the
    base never goes non-positive and ``alpha`` within ``[0.001, 2]``.

    The parameters are strongly coupled near ``x ~ -shift``: well-sampled
    decreasing data recovers the true parameters, while increasing data
    converges to a nearby parameter set that still matches the curve.
    """

    @staticmethod
    def _fit_function(  # type: ignore[override]
        x: np.ndarray, amplitude: float, shift: float, alpha: float, offset: float = 0.0
    ) -> np.ndarray:
        y = amplitude * (x + shift) ** -alpha + offset
        return y

    def _get_bounds(self, x: np.ndarray, y: np.ndarray) -> tuple:
        if np.median(np.diff(y)) < 0:
            upper_bounds = [np.inf, np.max(x) / 2.0, 2.0, np.max(y)]
            lower_bounds = [0.0, 1e-5, 0.001, 0.0]
        else:
            upper_bounds = [0.0, np.max(x) / 2.0, 2.0, np.max(y)]
            lower_bounds = [-np.inf, 1e-5, 0.001, 0.0]
        return lower_bounds, upper_bounds

    def _get_initial_params(self, x: np.ndarray, y: np.ndarray) -> None | tuple | list:
        alpha = 0.3
        dt = np.median(np.diff(x))
        t0 = max(dt / 2.0, 1e-4)
        c = max(y[-1], 0.0)
        # `y[0] - y[-1]` carries the sign of the trend, which keeps the
        # amplitude guess inside the bounds for both orientations.
        return (max(y[0] - y[-1], -1e3), t0, alpha, c)

    def _create_nan_result(self):
        return PowerLawFit()

    def _create_result(self, popt: tuple):
        return PowerLawFit(*popt)
