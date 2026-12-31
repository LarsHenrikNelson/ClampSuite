import warnings
from dataclasses import InitVar, dataclass
from typing import ClassVar

import numpy as np
from scipy import interpolate, signal

from .base import Preprocessor, register_preprocessor


@dataclass
class Resample(Preprocessor):
    """Base class of the resampling steps. Later steps use the new sampling rate."""

    module: ClassVar[str] = "resample"

    @property
    def fs_multiplier(self):
        raise NotImplementedError("Resample class must implement fs_multiplier method.")


@register_preprocessor
@dataclass
class BSpline(Resample):
    """Increase the sampling rate with an interpolating spline.

    Attributes:
        k: Degree of the spline.
        order: Factor of the sampling rate.
    """

    k: int = 3
    order: int = 4

    name: ClassVar[str] = "b_spline"

    @property
    def fs_multiplier(self):
        return self.order

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        x = np.arange(array.size) / fs
        x_new = np.arange(array.size * self.order) / (fs * self.order)
        bspline = interpolate.make_interp_spline(x, array, k=self.k)
        return bspline(x_new)


@register_preprocessor
@dataclass
class Pchip(Resample):
    """Increase the sampling rate with a monotonic cubic interpolation (PCHIP).

    Unlike :class:`BSpline` it does not overshoot: the new samples are always between
    the two neighboring recorded samples. The new samples after the last recorded one
    have its value.

    Attributes:
        k: Deprecated and ignored, because PCHIP is always cubic. Passing it gives a
            ``FutureWarning``. It will be removed in a future release.
        order: Factor of the sampling rate.
    """

    k: InitVar[int | None] = None
    order: int = 4

    name: ClassVar[str] = "pchip_spline"

    def __post_init__(self, k: int | None):
        if k is not None:
            warnings.warn(
                "The setting k of Pchip is ignored, because PCHIP is always cubic. "
                "It will be removed in a future release.",
                FutureWarning,
                stacklevel=3,
            )

    @property
    def fs_multiplier(self):
        return self.order

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        x = np.arange(array.size) / fs
        x_new = np.arange(array.size * self.order) / (fs * self.order)
        # An extrapolated cubic could leave the range of the data.
        x_new = np.minimum(x_new, x[-1])
        return interpolate.PchipInterpolator(x, array)(x_new)


@register_preprocessor
@dataclass
class Polyphase(Resample):
    """Change the sampling rate by ``up / down``, with a filter against aliasing.

    Attributes:
        up: Factor the sampling rate is multiplied by.
        down: Factor the sampling rate is divided by.
    """

    up: int = 8
    down: int = 2

    name: ClassVar[str] = "polyphase"

    @property
    def fs_multiplier(self):
        return self.up / self.down

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        y_up = signal.resample_poly(array - array[0], self.up, self.down) + array[0]
        return y_up


@register_preprocessor
@dataclass
class Decimate(Resample):
    """Decrease the sampling rate, with a filter against aliasing.

    Attributes:
        q: Factor the sampling rate is divided by.
    """

    q: int = 4

    name: ClassVar[str] = "decimate"

    @property
    def fs_multiplier(self):
        return 1 / self.q

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        return signal.decimate(array, self.q)
