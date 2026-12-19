from dataclasses import asdict
from typing import Literal, TypeAlias

import numpy as np
from scipy import signal
from scipy.fft import fft, ifft

from ...preprocess.filter import FIRFilter
from ..template_psc import TemplateParams, create_template

EventMethods: TypeAlias = Literal["fft", "weiner", "template_match"]


def noise_mad(signal):
    mad = np.median(np.abs(signal - np.median(signal)))
    noise_std = mad / 0.6745
    return noise_std


def deconvolve_array(
    array: np.ndarray,
    fs: float,
    template_params: TemplateParams,
    decon_type: Literal["fft", "weiner"],
    filter_settings: FIRFilter,
) -> np.ndarray:
    """Deconvolve a filtered signal with a synthetic PSC template.

    The Wiener deconvolution equation can be found on GitHub from pbmanis
    and danstowell. The basic idea behind this function is deconvolution
    or division in the frequency domain. The fft deconvolution type is the
    most simple and default choice and is also what the original paper
    used.

    Pernía-Andrade, A. J. et al. A Deconvolution-Based Method with High
    Sensitivity and Temporal Resolution for Detection of Spontaneous
    Synaptic Currents In Vitro and In Vivo. Biophysical Journal 103,
    1429–1439 (2012).

    Parameters
    ----------
    array : Filtered signal in a numpy array form. There are edge effects if
        an unfiltered signal is used.
    fs : Sampling rate of the signal in Hz.
    template_params : Parameters used to build the PSC template kernel. The
        template's ``sample_rate`` must match ``fs``.
    decon_type : ``"fft"`` performs plain division in the frequency domain;
        ``"weiner"`` regularizes the division with the dynamic
        noise-to-signal power ratio estimated from the data.
    filter_settings : FIR filter applied to the deconvolved signal; the
        division amplifies high frequency noise that the filter removes.

    Returns
    -------
    deconvolved_array: numpy array
        Time domain deconvolved signal that is returned for filtering.

    """
    # The kernel needs to be the same length as the array that is being
    # deconvolved.
    template = create_template(**asdict(template_params))
    if len(array) < len(template):
        raise ValueError(
            f"The signal ({len(array)} samples) is shorter than the "
            f"template ({len(template)} samples); increase the template "
            "params' length or spacer, or use a longer signal."
        )
    kernel = np.hstack((template, np.zeros(len(array) - len(template))))
    H = fft(kernel)

    # Choose the method for finding minis. FFT and Wiener are almost identical.
    # Convolution is similar to template fitting (correlation).
    if decon_type == "fft":
        deconvolved_array = np.real(ifft(fft(array) / H))
    elif decon_type == "weiner":
        noise_std = noise_mad(array)
        signal_var = np.var(array)
        # Wiener regularization is the noise-to-signal power ratio.
        # 1f78b3d made the regularization dynamic but carried the `**2`
        # over from the fixed-`lambd` era, which under-regularized by
        # the squared SNR.
        lambda_reg = noise_std**2 / (signal_var + 1e-10)

        deconvolved_array = np.real(
            ifft(fft(array) * np.conj(H) / (H * np.conj(H) + lambda_reg))
        )
    else:
        raise ValueError(
            f"decon_type '{decon_type}' not recognized; use 'fft' or 'weiner'."
        )
    deconvolved_array = filter_settings(
        deconvolved_array - deconvolved_array.mean(), fs
    )
    return deconvolved_array


def template_match(array: np.ndarray, template_params: TemplateParams) -> np.ndarray:
    """Correlate the signal with a synthetic PSC template.

    Output index ``i`` is the template laid over ``array[i:i + len(template)]``
    (tail zero-padded), so an event is detected at ``onset - spacer`` — the same
    alignment as ``deconvolve_array``. (``mode="same"`` centred the template and
    placed detections ~half a template after the onset, past the event's peak.)
    The template must have the events' sign for events to correlate positively.
    """
    template = create_template(**asdict(template_params))
    full = signal.correlate(array, template, mode="full")
    return full[template.size - 1 : template.size - 1 + array.size]


def _rms(array: np.ndarray) -> tuple[float, float]:
    # Get the top and bottom 2.5% cutoff.
    bottom, top = np.percentile(array, [2.5, 97.5])

    # Return the middle values.
    middle = array[(array > bottom) & (array < top)]
    # Calculate the mean and rms.
    mu = np.mean(middle)
    rms = np.sqrt(np.mean(np.square(middle - mu)))

    return mu, rms


def find_events(
    array: np.ndarray, mini_spacing: float, sensitivity: float, fs: float
) -> np.ndarray:
    # This is not the method from the original paper but it works a
    # lot better. The original paper used 4*std of the deconvolved array.
    # The problem with that method is that interneurons needs a
    # different sensitivity setting. I wanted to keep the settings as
    # consistent as possible between different cell types.

    mu, rms = _rms(array)

    # Find the events.
    peaks, _ = signal.find_peaks(
        array - mu,
        height=sensitivity * (rms),
        distance=mini_spacing * (fs / 1000),
        prominence=rms,
    )
    return peaks
