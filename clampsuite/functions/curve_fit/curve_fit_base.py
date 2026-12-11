from abc import ABC, abstractmethod
from typing import Any, Generic, NamedTuple, TypeVar

import numpy as np
from scipy.optimize import curve_fit

T = TypeVar("T", bound=NamedTuple)


class ModelMetrics(NamedTuple):
    reduced_chisq: float = np.nan
    r2: float = np.nan
    residuals: np.ndarray = np.array([])
    parameter_uncertainties: np.ndarray = np.array([])
    correlation_matrix: np.ndarray = np.array([])
    condition_number: float = np.nan


class CurveFitBase(ABC, Generic[T]):
    _params: T
    _model_metrics: ModelMetrics
    _fit_success: bool

    def __init__(self):
        self._params = self._create_nan_result()
        self._model_metrics = ModelMetrics()
        self._fit_success = False
        self._pcov = None

    @property
    def params(self) -> T:
        return self._params

    @staticmethod
    @abstractmethod
    def _fit_function(x: np.ndarray, *params: Any, **kwargs: Any) -> np.ndarray:
        pass

    @abstractmethod
    def _create_result(self, popt: tuple) -> T:
        pass

    @abstractmethod
    def _create_nan_result(self) -> T:
        pass

    def _get_initial_params(self, x: np.ndarray, y: np.ndarray) -> None | tuple | list:
        return None

    def _get_bounds(self, x: np.ndarray, y: np.ndarray) -> None | tuple:
        return None

    def predict(self, x: np.ndarray) -> np.ndarray:
        # `_params` is always a (NaN-filled) namedtuple, never None, so a
        # not-yet-run or failed fit is tracked by `_fit_success`: without a
        # successful fit there are no valid parameters to predict with.
        if not self._fit_success:
            raise ValueError(
                "Must call fit() before predict() and the fit must succeed"
            )
        return self._fit_function(x, *self._params)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        bounds: tuple[list, list]
        | tuple[np.ndarray, np.ndarray]
        | tuple[float, float]
        | None = None,
        p0: tuple | list | np.ndarray | None = None,
        **kwargs,
    ):
        """Fit the model parameters to ``x``/``y`` data.

        Args:
            x: x data.
            y: y data.
            bounds: Lower and upper parameter bounds. When ``None`` the
                model's ``_get_bounds`` is used, falling back to scipy's
                unbounded box.
            p0: Initial parameter guess. When ``None`` the model's
                ``_get_initial_params`` is used, falling back to scipy's
                all-ones default. An explicit guess takes precedence over
                the model's own and must lie within the effective bounds;
                an infeasible guess fails the fit to the all-NaN result
                like any other failure (it is not clipped).
            **kwargs: Additional keyword arguments forwarded to
                ``scipy.optimize.curve_fit``.

        Returns:
            The fitted, or all-NaN on failure, parameter namedtuple.
        """
        y = np.asarray(y)
        x = np.asarray(x)
        temp_result = self._create_nan_result()
        if len(y) <= len(temp_result):
            self._params = self._create_nan_result()
            self._fit_success = False
            return self._params
        try:
            if p0 is None:
                p0 = self._get_initial_params(x, y)
            if bounds is None:
                bounds = self._get_bounds(x, y)
            if bounds is None:
                # scipy's curve_fit rejects an explicit `bounds=None`
                # (prepare_bounds iterates it); its signature default is
                # the unbounded box, so fall back to that.
                bounds = (-np.inf, np.inf)

            popt, pcov = curve_fit(
                self._fit_function, x, y, p0=p0, bounds=bounds, **kwargs
            )

            self._params = self._create_result(popt)
            self._pcov = pcov

            self._fit_success = True

        except RuntimeError as _:
            self._params = self._create_nan_result()
            self._fit_success = False
        except IndexError as _:
            self._params = self._create_nan_result()
            self._fit_success = False
        except ValueError as _:
            self._params = self._create_nan_result()
            self._fit_success = False

        return self._params

    def compute_model_metrics(self, x, y):
        if self._pcov is None:
            raise ValueError("Must call fit() before compute_model_metrics()")
        else:
            chisq = self._reduced_chisq(len(self._params), x, y)
            uncertain = self._parameter_uncertainties(self._params, self._pcov)
            residuals = self._residuals(x, y)
            r2 = self._r_squared(x, y)
            correlate = self._correlation(self._pcov)
            condition = self._condition_number(self._pcov)
            self._model_metrics = ModelMetrics(
                chisq, r2, residuals, uncertain, correlate, condition
            )

    def _reduced_chisq(self, n_params: int, x: np.ndarray, y: np.ndarray) -> float:
        y_fit = self.predict(x)
        resid = y - y_fit
        chi_sq = np.sum(resid**2)
        dof = len(y) - n_params
        return chi_sq / dof

    def _parameter_uncertainties(self, popt, pcov) -> np.ndarray:
        param_errors = np.sqrt(np.diag(pcov))
        relative_errors = param_errors / np.abs(popt) * 100
        return relative_errors

    def _r_squared(self, x: np.ndarray, y: np.ndarray) -> float:
        y_fit = self.predict(x)
        ss_res = np.sum((y - y_fit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared

    def _correlation(self, pcov) -> np.ndarray:
        std_devs = np.sqrt(np.diag(pcov))
        correlation_matrix = pcov / np.outer(std_devs, std_devs)
        return correlation_matrix

    def _residuals(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        y_fit = self.predict(x)
        return y - y_fit

    def _condition_number(self, pcov) -> float:
        # Condition number of the covariance matrix; the field used to be
        # misnamed `fim` (it is not a Fisher information matrix).
        return np.linalg.cond(pcov)
