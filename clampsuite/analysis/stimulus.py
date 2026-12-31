"""Stimulus times, shared by the analyses of evoked responses."""

from collections.abc import Sequence

import pandas as pd

from ..loader import AcquisitionData


def stimulus_starts(
    acq_data: AcquisitionData,
    pulse_starts: Sequence[float] | None = None,
    digital_channel: int | None = None,
) -> list[float]:
    """Start of every stimulation pulse of an acquisition in ms.

    The first of these that exists is used: ``pulse_starts``, the digital output
    pulses, the command pulses.

    Args:
        acq_data: The acquisition.
        pulse_starts: Pulse starts in ms, if they are given by the user.
        digital_channel: Digital output that triggers the stimulus. Only needed when
            more than one has pulses.

    Raises:
        ValueError: If there are no pulses, or if the digital output is unclear.
    """
    if pulse_starts is not None:
        return list(pulse_starts)
    pulses = acq_data.digital_pulses
    channels = sorted({pulse.channel for pulse in pulses})
    channel = digital_channel
    if channel is None and len(channels) > 1:
        raise ValueError(
            f"digital outputs {channels} all have pulses, set digital_channel"
        )
    if channel is not None and channel not in channels:
        raise ValueError(f"digital output {channel} has no pulses, only {channels}")
    if channels:
        return [p.start for p in pulses if channel is None or p.channel == channel]
    # Odd segments are the pulses, see ``PulseSegment``.
    starts = [s.start for s in acq_data.pulse_segments[1::2] if s.amp != 0]
    if not starts:
        raise ValueError("no stimulation pulses found, set pulse_starts")
    return starts


def pulse_protocols(pulse_params: pd.DataFrame) -> pd.Series:
    """A label for every row of a pulse table, equal for acquisitions with the same
    times between their pulses.
    """
    # Pulse times that differ by less than 10 us are the same protocol.
    return pulse_params.groupby("Acq Number")["Time After First Pulse (ms)"].transform(
        lambda times: str(tuple(times.round(2)))
    )
