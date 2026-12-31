"""Spike-train adaptation and regularity measures.

Every function takes the spike times of one train (any time unit, sorted
ascending) and returns a unit-free float. Trains with fewer than three spikes
(fewer than two inter-spike intervals, ISIs) give NaN.
"""

import numpy as np


def local_sfa(event_times):
    """Local variation (LV) of the inter-spike intervals.

    Shinomoto, Shima and Tanji (2003). Differences in Spiking Patterns Among
    Cortical Neurons. Neural Computation, 15, 2823-2842:

        LV = 3 / (n - 1) * sum((ISI_i - ISI_{i+1})**2 / (ISI_i + ISI_{i+1})**2)

    LV compares each ISI with the next, so it measures local irregularity and is
    insensitive to slow rate changes. 0 for a perfectly regular train, about 1
    for a Poisson train, above 1 for bursting. Inspired by Easy Electrophysiology
    (https://github.com/easy-electrophysiology).

    Args:
        event_times: Spike times.

    Returns:
        float: LV; NaN with fewer than three spikes or if two consecutive ISIs are
        both zero.
    """

    if len(event_times) < 3:
        local_var = np.nan
    else:
        iei = np.diff(event_times)
        isi_shift = iei[1:]
        isi_cut = iei[:-1]
        n_minus_1 = len(isi_cut)
        divisor = (isi_cut + isi_shift) ** 2
        has_zeros = np.any(divisor == 0)
        if not has_zeros:
            local_var = np.sum((3 * (isi_cut - isi_shift) ** 2) / divisor) / n_minus_1
        else:
            local_var = np.nan
    return local_var


def divisor_sfa(event_times):
    """Spike frequency adaptation as the first ISI over the last ISI.

    1 for a regular train, below 1 when the train slows down (adapts), above 1
    when it speeds up. Inspired by Easy Electrophysiology
    (https://github.com/easy-electrophysiology).

    Args:
        event_times: Spike times.

    Returns:
        float: ``ISI_first / ISI_last``; NaN with fewer than three spikes.
    """
    if len(event_times) > 2:
        iei = np.diff(event_times)
        sfa_divisor = iei[0] / iei[-1]
    else:
        sfa_divisor = np.nan
    return sfa_divisor


def ai_sfa(event_times):
    """Accommodation index: mean normalized difference of consecutive ISIs.

    Druckmann et al. (2007). A novel multiple objective optimization framework for
    constraining conductance-based neuron models by experimental data. Frontiers in
    Neuroscience, 1, 7-18 (equation 3, here without skipping the first ISIs):

        AI = mean((ISI_{i+1} - ISI_i) / (ISI_{i+1} + ISI_i))

    0 for a regular train, positive when the ISIs lengthen (the train slows
    down, i.e. adapts), negative when they shorten (the train speeds up). Bounded
    in [-1, 1]. Pairs of zero ISIs count as 0.

    Args:
        event_times: Spike times.

    Returns:
        float: AI; NaN with fewer than three spikes or if every ISI is zero.
    """
    times = np.asarray(event_times, dtype=float)
    if times.size < 3 or times[0] == times[-1]:
        return np.nan
    change = np.diff(times, n=2)
    # Two consecutive ISIs together span every other spike.
    span = times[2:] - times[:-2]
    index = np.divide(change, span, out=np.zeros_like(span), where=span > 0)
    return float(index.mean())


def adaptation_index(event_times):
    """Early adaptation as the first ISI over the second ISI.

    Captures adaptation over the first three spikes, where it is usually
    strongest. 1 for a regular onset, below 1 when the second interval is longer
    (the train slows down), above 1 when it is shorter (an initial doublet or
    acceleration). Compare ``divisor_sfa``, which uses the last ISI instead of
    the second.

    Args:
        event_times: Spike times.

    Returns:
        float: ``ISI_1 / ISI_2``; NaN with fewer than three spikes.
    """
    if len(event_times) > 2:
        ieis = np.diff(event_times)
        adapt = ieis[0] / ieis[1]
    else:
        adapt = np.nan
    return adapt


def coefficient_of_variation(event_times):
    """Coefficient of variation (CV) of the inter-spike intervals.

    ``std(ISI) / mean(ISI)`` (population standard deviation). 0 for a perfectly
    regular train, about 1 for a Poisson train. Unlike ``local_sfa`` it is also
    raised by slow rate changes across the train.

    Args:
        event_times: Spike times.

    Returns:
        float: CV; NaN with fewer than three spikes.
    """
    if len(event_times) > 2:
        iei = np.diff(event_times)
        adapt = np.std(iei) / np.mean(iei)
    else:
        adapt = np.nan
    return adapt
