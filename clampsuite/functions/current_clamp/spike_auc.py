import numpy as np
import scipy.integrate as sci

AUC_KEYS = ["auc", "auc_left", "auc_right"]


def find_spk_auc(voltages: np.ndarray, start: int, end: int, fs: float):
    """Area of a spike above its threshold in mV * ms.

    Args:
        voltages: Voltage trace in mV.
        start: Threshold of the spike in samples.
        end: End of the spike in samples.
        fs: Sampling rate in Hz.

    Returns:
        tuple: The whole area, and the areas before and after the peak.
    """
    volts = np.asarray(voltages[int(start) : int(end)])
    spike_threshold = voltages[start]
    x = np.arange(len(volts))
    xvals = np.linspace(x[0], x[-1], num=x.size * 10)
    yinterp = np.interp(xvals, x, volts)
    peak = np.argmax(yinterp)
    indices = np.where(yinterp > spike_threshold)[0]
    splits = np.where(np.diff(indices) > 1)[0]
    if len(splits) > 0:
        indices = indices[: splits[0]]
    if len(indices) > 0:
        start_index = indices[0]
        end_index = indices[-1]
    else:
        start_index = 0
        end_index = len(yinterp) - 2
    yinterp = yinterp - yinterp[start_index]
    dx = 0.1 / (fs / 1000)  # ms, ten points per sample
    auc = (
        sci.trapezoid(yinterp[indices[:-1]], dx=dx),
        sci.trapezoid(yinterp[start_index : peak + 1], dx=dx),
        sci.trapezoid(yinterp[peak : end_index + 1], dx=dx),
    )
    return auc


def find_all_spk_auc(
    voltages: np.ndarray,
    spike_thresholds: np.ndarray,
    pulse_end: int,
    fs: float,
):
    auc = {key: np.zeros(len(spike_thresholds)) for key in AUC_KEYS}
    for index in range(len(spike_thresholds)):
        if index < (len(spike_thresholds) - 1):
            end = spike_thresholds[index + 1]
        else:
            if index != 0:
                temp = (
                    int((spike_thresholds[index] - spike_thresholds[index - 1]) * 1.25)
                    + spike_thresholds[index]
                )
                end = min(temp, pulse_end)
            else:
                end = pulse_end
        output = find_spk_auc(
            voltages,
            spike_thresholds[index],
            end,
            fs,
        )
        for key, value in zip(AUC_KEYS, output):
            auc[key][index] = value
    return auc
