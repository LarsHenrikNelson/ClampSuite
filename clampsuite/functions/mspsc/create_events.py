from typing import NamedTuple

from .event import PostsynapticEvent


class EventCriteria(NamedTuple):
    mini_spacing: float
    amp_threshold: float
    min_rise_time: float
    max_rise_time: float
    min_decay_time: float
    decay_rise: bool


def check_event(
    event: PostsynapticEvent,
    previous_event: PostsynapticEvent | None,
    event_criteria: EventCriteria,
) -> bool:
    """Screen an analyzed event against the experimenter's criteria.

    Args:
        event: An analyzed PostsynapticEvent.
        previous_event: The event preceding ``event`` in the acquisition
            (``None`` for the first event, which is only held to the
            ``mini_spacing`` distance from the start of the acquisition).
        event_criteria: The screening criteria set by the experimenter.

    Returns:
        Bool: Boolean value can be used to determine if
        the event qualifies for inclusion in final events.
    """

    # Retrieve the peak of the previous event.
    if previous_event is None:
        prior_peak = 0
    else:
        prior_peak = previous_event["peak_index"] / (previous_event.fs / 1000)

    # Retrieve the peak to compare to values set
    # by the experimenter.
    event_peak = event["peak_index"] / (event.fs / 1000)

    # The function checks, in order of importance, the
    # qualities of the event.
    event_start = event["start_index"] / (event.fs / 1000)
    if (
        (event_peak - prior_peak) < event_criteria.mini_spacing
        or event.amplitude() <= event_criteria.amp_threshold
        or event.rise_time() <= event_criteria.min_rise_time
        or event.rise_time() >= event_criteria.max_rise_time
        or event.est_tau() <= event_criteria.min_decay_time
        or event.est_tau() < 0
        or event_start > event_peak
    ):
        return False
    elif event_criteria.decay_rise and event.est_tau() <= event.rise_time():
        return False
    else:
        return True
