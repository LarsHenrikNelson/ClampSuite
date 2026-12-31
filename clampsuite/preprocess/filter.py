from dataclasses import dataclass
from typing import ClassVar, Literal, NamedTuple, TypeAlias

import numpy as np
from scipy import signal

from .base import Preprocessor, register_preprocessor

Windows = Literal[
    "hann",
    "hamming",
    "blackmanharris",
    "barthann",
    "nuttall",
    "blackman",
    "tukey",
    "kaiser",
    "gaussian",
    "parzen",
]


class FilterError(NamedTuple):
    passed: bool
    error_message: str


def check_fir_filter_input(high_pass, high_width, low_pass, low_width, fs):
    if high_pass is not None and high_width is not None:
        if high_pass < high_width:
            return FilterError(False, "High_pass must be large than high_width.")
        if high_pass < 0 or high_width < 0:
            return FilterError(False, "Filter settings cannot be less than 0.")
        if high_pass > (fs / 2) or high_width > (fs / 2):
            return FilterError(
                False, "Filter settings cannot be greater than the sample rate."
            )
    if low_pass is not None and low_width is not None:
        if (low_pass + low_width) >= (fs / 2):
            return FilterError(False, "Low_pass + low_width must be less than fs")
        if low_pass < 0 or low_width < 0:
            return FilterError(False, "Filter settings cannot be less than 0.")
        if low_pass > (fs / 2) or low_width > (fs / 2):
            return FilterError(
                False,
                "Filter settings cannot be greater than the half the sample rate.",
            )
    if high_pass is not None and high_width is None:
        return FilterError(
            False, "High_width must be provided if high_pass is provided"
        )
    if low_pass is not None and low_width is None:
        return FilterError(False, "Low_width must be provided if low_pass is provided")
    if high_width is not None and high_pass is None:
        return FilterError(
            False, "High_pass must be provided if high_width is provided"
        )
    if low_width is not None and low_pass is None:
        return FilterError(False, "Low_pass must be provided if low_width is provided")
    if low_pass is not None and high_pass is not None and low_pass < high_pass:
        return FilterError(False, "Low_pass must be greater than high_pass.")
    if low_pass is not None and low_pass == 0:
        return FilterError(False, "Low_pass must be greater than 0.")
    if high_pass is not None:
        if high_pass > (fs / 2):
            return FilterError(False, "High pass must be greater than half the fs")
        if high_pass == 0:
            return FilterError(False, "High_pass must be greater than 0")
    return FilterError(True, "")


def check_iir_filter_input(high_pass, low_pass, fs):
    if high_pass is None and low_pass is None:
        return FilterError(False, "High_pass or low_pass or both must be provided.")
    if high_pass is not None and high_pass > fs / 2:
        return FilterError(False, "High_pass must be less than fs.")
    if low_pass is not None and low_pass > fs / 2:
        return FilterError(False, "High_pass must be less than fs.")
    if high_pass is not None and low_pass is not None and low_pass < high_pass:
        return FilterError(False, "High_pass must be less than low_pass.")
    return FilterError(True, "")


def zero_phase_convolve(b: np.ndarray, a: float | None, array: np.ndarray):
    output = np.convolve(array, b, mode="full")
    wlen = b.size // 2
    output = output[wlen : array.size + wlen]
    return output


@dataclass
class Filter(Preprocessor):
    """Base class of the filters."""

    module: ClassVar[str] = "filter"


@register_preprocessor
@dataclass
class MedianFilter(Filter):
    """Median of a moving window.

    Attributes:
        filter_type: Not used.
        order: Length of the window in samples. An even number raises a ``ValueError``.
    """

    filter_type: str = "median"
    order: int = 5

    name: ClassVar[str] = "median"

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        order = int(self.order)
        if order < 1 or order % 2 == 0:
            raise ValueError(f"order must be a positive odd number, got {self.order}.")
        filt_array = signal.medfilt(array, order)
        return filt_array


@register_preprocessor
@dataclass
class NoFilter(Filter):
    """Return the trace unchanged."""

    name: ClassVar[str] = "None"

    def __call__(self, array: np.ndarray, fs: float) -> np.ndarray:
        return array


@register_preprocessor
@dataclass
class EWMAFilter(Filter):
    """Exponentially weighted moving average, forward and backward (no delay).

    Attributes:
        filter_type: ``"ewma"`` is recursive. ``"ewma_a"`` uses a window of
            ``window + 1`` samples.
        window: Number of samples that have ``sum_proportion`` of the weight.
        sum_proportion: Fraction of the weight in ``window``, between 0 and 1.
    """

    filter_type: Literal["ewma", "ewma_a"] = "ewma"
    window: int = 30
    sum_proportion: float = 0.5

    name: ClassVar[str] = "ewma"

    def __call__(self, array: np.ndarray | list, fs: float) -> np.ndarray:
        return self.ewma_filter(array, fs)

    def ewma_filter(self, array: np.ndarray | list, fs: float):
        alpha = 1 - np.exp(np.log(1 - self.sum_proportion) / self.window)
        if self.filter_type == "ewma_a":
            num = np.power(1.0 - alpha, np.arange(self.window + 1))
            b = num / np.sum(num)
            a: list[float] | float = 1
        else:
            b = [alpha]
            # Restored from the legacy implementation; with ``a = 1`` the
            # filter degenerates into a pure gain.
            a = [1, alpha - 1]
        filtered = signal.filtfilt(b, a, array)
        return filtered


@register_preprocessor
@dataclass
class SavgolFilter(Filter):
    """Savitzky-Golay filter: a polynomial fitted to a moving window.

    Attributes:
        window_length: Length of the window in samples.
        polyorder: Degree of the polynomial. Must be less than ``window_length``.
        mode: How the ends are extended, see :func:`scipy.signal.savgol_filter`.
        deriv: Order of the derivative. 0 only smooths.
        delta: Time between two samples. Only used for derivatives.
    """

    filter_type = "savgol"
    window_length: int = 11
    polyorder: int = 3
    mode: Literal["mirror", "constant", "nearest", "wrap", "interp"] = "nearest"
    deriv: int = 0
    delta: float = 1.0

    name: ClassVar[str] = "savgol"

    def __call__(self, array: np.ndarray | list, fs: float) -> np.ndarray:
        filtered_array = signal.savgol_filter(
            array,
            self.window_length,
            self.polyorder,
            deriv=self.deriv,
            delta=self.delta,
            mode=self.mode,
        )
        return filtered_array


@register_preprocessor
@dataclass
class WienerFilter(Filter):
    """Wiener filter, see :func:`scipy.signal.wiener`.

    Attributes:
        mysize: Length of the window in samples.
        noise: Power of the noise. ``None`` estimates it from the trace.
    """

    filter_type = "wiener"
    mysize: int = 3
    noise: float | None = None

    name: ClassVar[str] = "wiener"

    def __call__(self, array: np.ndarray | list, fs: float) -> np.ndarray:
        filtered_array = signal.wiener(array, mysize=self.mysize, noise=self.noise)
        return filtered_array


@register_preprocessor
@dataclass
class FIRFilter(Filter):
    """FIR filter designed with a window. It does not delay the signal.

    At least one of ``high_pass`` and ``low_pass`` is needed. ``None`` turns one off.
    Frequencies are in Hz.

    Attributes:
        filter_type: ``"fir_zero"`` filters forward and backward, so the attenuation
            is applied twice. ``"fir"`` filters once.
        order: Number of coefficients. Use an odd number.
        high_pass: Frequencies above it are kept.
        high_width: Width of the transition below ``high_pass``.
        low_pass: Frequencies below it are kept.
        low_width: Width of the transition above ``low_pass``.
        window: Window of the design.
        beta_sigma: Shape of the ``"kaiser"`` window (beta) or standard deviation of
            the ``"gaussian"`` window in samples. The other windows do not use it.
            ``None`` uses a beta of 5.65, which is made for an attenuation of 60 dB,
            or a standard deviation of ``(order - 1) / 5``.
    """

    filter_type: Literal["fir", "fir_zero"] = "fir_zero"
    order: int = 301
    high_pass: float | None = None
    high_width: float = 300
    low_pass: float | None = 500
    low_width: float = 200
    window: Windows = "hann"
    beta_sigma: float | None = None

    name: ClassVar[str] = "fir"

    def _window(self) -> str | tuple[str, float]:
        """Window for SciPy, with its parameter if it needs one."""
        if self.window == "kaiser":
            if self.beta_sigma is None:
                return ("kaiser", float(signal.kaiser_beta(60)))
            return ("kaiser", self.beta_sigma)
        if self.window == "gaussian":
            if self.beta_sigma is None:
                return ("gaussian", (self.order - 1) / 5)
            if self.beta_sigma <= 0:
                raise ValueError(
                    "beta_sigma must be greater than 0 for a gaussian window, "
                    f"got {self.beta_sigma}."
                )
            return ("gaussian", self.beta_sigma)
        return self.window

    def __call__(self, array: np.ndarray, fs: float):
        if self.high_pass is None and self.low_pass is None:
            raise ValueError("High_pass or low_pass or both must be provided.")
        # Verified against the legacy implementation: "fir_zero" filters
        # forward-backward (zero phase, matching the IIR "*_zero" ->
        # sosfiltfilt convention); plain "fir" applies a single centered
        # convolution pass.
        if "zero" in self.filter_type:
            filt_func = signal.filtfilt
        else:
            filt_func = zero_phase_convolve
        window = self._window()
        if self.high_pass is not None and self.low_pass is not None:
            filt = signal.firwin2(
                self.order,
                freq=[
                    0,
                    self.high_pass - self.high_width,
                    self.high_pass,
                    self.low_pass,
                    self.low_pass + self.low_width,
                    fs / 2,
                ],
                gain=[0, 0, 1, 1, 0, 0],
                window=window,
                fs=fs,
            )
            filt_array = filt_func(filt, 1.0, array)
        elif self.high_pass is not None and self.low_pass is None:
            filt = signal.firwin2(
                self.order,
                freq=[
                    0,
                    self.high_pass - self.high_width,
                    self.high_pass,
                    fs / 2,
                ],
                gain=[0, 0, 1, 1],
                window=window,
                fs=fs,
            )
            filt_array = filt_func(filt, 1.0, array)
        elif self.high_pass is None and self.low_pass is not None:
            filt = signal.firwin2(
                self.order,
                freq=[
                    0,
                    self.low_pass,
                    self.low_pass + self.low_width,
                    fs / 2,
                ],
                gain=[1, 1, 0, 0],
                window=window,
                fs=fs,
            )
            filt_array = filt_func(filt, 1.0, array)
        return filt_array


@register_preprocessor
@dataclass
class RemezFilter(Filter):
    """FIR filter designed with the Remez algorithm, forward and backward (no delay).

    At least one of ``high_pass`` and ``low_pass`` is needed. ``None`` turns one off.
    Frequencies are in Hz.

    Attributes:
        filter_type: Not used. The filter always runs forward and backward.
        order: Number of coefficients. Use an odd number.
        high_pass: Frequencies above it are kept.
        high_width: Width of the transition below ``high_pass``.
        low_pass: Frequencies below it are kept.
        low_width: Width of the transition above ``low_pass``.
    """

    filter_type: Literal["remez", "remez_zero"] = "remez_zero"
    order: int = 301
    high_pass: float | None = None
    high_width: float = 300
    low_pass: float | None = 500
    low_width: float = 200

    name: ClassVar[str] = "remez"

    def __call__(self, array: np.ndarray | list, fs: float) -> np.ndarray:
        if self.high_pass is None and self.low_pass is None:
            raise ValueError("High_pass or low_pass or both must be provided.")
        if self.high_pass is not None and self.low_pass is not None:
            filt = signal.remez(
                self.order,
                [
                    0,
                    self.high_pass - self.high_width,
                    self.high_pass,
                    self.low_pass,
                    self.low_pass + self.low_width,
                    fs / 2,
                ],
                [0, 1, 0],
                fs=fs,
            )
            filt_acq = signal.filtfilt(filt, 1.0, array)
        elif self.high_pass is not None and self.low_pass is None:
            hi = signal.remez(
                self.order,
                [
                    0,
                    self.high_pass - self.high_width,
                    self.high_pass,
                    fs / 2,
                ],
                [0, 1],
                fs=fs,
            )
            filt_acq = signal.filtfilt(hi, 1.0, array)
        elif self.high_pass is None and self.low_pass is not None:
            lo = signal.remez(
                self.order,
                [
                    0,
                    self.low_pass,
                    self.low_pass + self.low_width,
                    fs / 2,
                ],
                [1, 0],
                fs=fs,
            )
            filt_acq = signal.filtfilt(lo, 1.0, array)
        return filt_acq


@register_preprocessor
@dataclass
class IIRFilter(Filter):
    """Butterworth or Bessel filter.

    At least one of ``high_pass`` and ``low_pass`` is needed. ``None`` turns one off.

    Attributes:
        filter_type: Kind of filter. The ``_zero`` types filter forward and backward:
            no delay, and the attenuation is applied twice. The others delay the
            signal.
        order: Order of the filter.
        high_pass: Cutoff of the high-pass filter in Hz.
        low_pass: Cutoff of the low-pass filter in Hz.
    """

    filter_type: Literal["bessel", "butterworth", "bessel_zero", "butterworth_zero"] = (
        "butterworth_zero"
    )
    order: int = 4
    high_pass: float | None = None
    low_pass: float | None = 500

    name: ClassVar[str] = "iir"

    def __call__(self, array: np.ndarray | list, fs: float) -> np.ndarray:
        if self.high_pass is None and self.low_pass is None:
            raise ValueError("High_pass or low_pass or both must be provided.")
        if "bessel" in self.filter_type:
            filt_design = signal.bessel
        else:
            filt_design = signal.butter

        if "zero" in self.filter_type:
            filt_func = signal.sosfiltfilt
        else:
            filt_func = signal.sosfilt

        if self.high_pass is not None and self.low_pass is not None:
            sos = filt_design(
                self.order,
                Wn=[self.high_pass, self.low_pass],
                btype="bandpass",
                output="sos",
                fs=fs,
            )
            filt_array = filt_func(sos, array)
            return filt_array
        elif self.high_pass is not None and self.low_pass is None:
            sos = filt_design(
                self.order,
                Wn=self.high_pass,
                btype="highpass",
                output="sos",
                fs=fs,
            )
            filt_array = filt_func(sos, array)
        elif self.high_pass is None and self.low_pass is not None:
            sos = filt_design(
                self.order,
                Wn=self.low_pass,
                btype="lowpass",
                output="sos",
                fs=fs,
            )
            filt_array = filt_func(sos, array)
        return filt_array


Filters: TypeAlias = (
    MedianFilter
    | EWMAFilter
    | SavgolFilter
    | FIRFilter
    | IIRFilter
    | RemezFilter
    | NoFilter
)
