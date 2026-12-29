from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from .acquisition_data import AcquisitionData


class BaseLoader(ABC):
    def __init__(self, callback_func: Callable = print):
        self.callback_func = callback_func

    @abstractmethod
    def load_files(
        self, file_paths: Sequence[Path | str]
    ) -> defaultdict[int, dict[int, AcquisitionData]]:
        pass

    def group_epochs(
        self, acquisitions: dict[int, AcquisitionData]
    ) -> defaultdict[int, dict[int, AcquisitionData]]:
        epoch_dict: defaultdict[int, dict[int, AcquisitionData]] = defaultdict(dict)
        for key, value in acquisitions.items():
            epoch_dict[value.epoch][key] = value
        return epoch_dict

    def set_cycle(self, acquisitions: dict[int, AcquisitionData]) -> None:
        """Number repeated acquisitions within each epoch.

        Acquisitions of one epoch with the same first-pulse amplitude are
        numbered 1, 2, ... in acquisition-number order.
        """
        epochs = {i.epoch for i in acquisitions.values()}

        amps = {
            i.pulse_segments[1].amp if len(i.pulse_segments) > 1 else 0.0
            for i in acquisitions.values()
        }
        cycle_tracker = {key: {i: 1 for i in amps} for key in epochs}

        acq_numbers = sorted(acquisitions.keys())
        for num in acq_numbers:
            value = acquisitions[num]
            amp = value.pulse_segments[1].amp if len(value.pulse_segments) > 1 else 0.0
            value.cycle = cycle_tracker[value.epoch][amp]
            cycle_tracker[value.epoch][amp] += 1
