import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from scipy.io import loadmat, matlab

from .acquisition_data import AcquisitionData, PulseSegment
from .base_loader import BaseLoader


class ScanImageLoader(BaseLoader):
    _epoch_map: ClassVar[dict[int, Literal["step", "ramp", "other"]]] = {
        0: "step",
        1: "ramp",
    }

    def __init__(self, callback_func: Callable = print):
        super().__init__(callback_func)

    def load_mat(self, filename: str | Path) -> dict:
        """
        This function loads a matlab file and puts it into a dictionary that is
        easy to use in python. The function was written by  on Stack Overflow.
        This function should be called instead of direct scipy.io.loadmat
        as it cures the problem of not properly recovering python dictionaries
        from mat files. It calls the function check keys to cure all entries
        which are still mat-objects.
        """

        def _check_vars(d):
            """
            Checks if entries in dictionary are mat-objects. If yes
            todict is called to change them to nested dictionaries
            """
            for key in d:
                if isinstance(d[key], matlab.mat_struct):
                    d[key] = _todict(d[key])
                elif isinstance(d[key], np.ndarray):
                    d[key] = _toarray(d[key])
            return d

        def _todict(matobj) -> dict:
            """
            A recursive function which constructs from matobjects nested dictionaries
            """
            d: dict[str, Any] = {}
            for strg in matobj._fieldnames:
                elem = matobj.__dict__[strg]
                if isinstance(elem, matlab.mat_struct):
                    d[strg] = _todict(elem)
                elif isinstance(elem, np.ndarray):
                    d[strg] = _toarray(elem)
                else:
                    d[strg] = elem
            return d

        def _toarray(ndarray) -> np.ndarray:
            """
            A recursive function which constructs ndarray from cellarrays
            (which are loaded as numpy ndarrays), recursing into the elements
            if they contain matobjects.
            """
            if ndarray.dtype != "float64":
                elem_list: list[Any] = []
                for sub_elem in ndarray:
                    if isinstance(sub_elem, matlab.mat_struct):
                        elem_list.append(_todict(sub_elem))
                    elif isinstance(sub_elem, np.ndarray):
                        elem_list.append(_toarray(sub_elem))
                    else:
                        elem_list.append(sub_elem)
                return np.array(elem_list)
            else:
                return ndarray

        data = loadmat(filename, struct_as_record=False, squeeze_me=True)
        return _check_vars(data)

    def find_stim_pulses(self, data_string: str) -> list[str]:
        m = re.findall("lastLinesUsed={(.*?)}\rstate", data_string)
        pulse_output: list[str] = []
        if len(m) == 1:
            names = m[0].split()
            pulse_output = [i.replace("'", "") for i in names]
            pulse_output = [i for i in pulse_output if i not in {"ao1", "ao0"}]
        else:
            raise ValueError("No pulses found in the data string")
        return pulse_output

    def find_pulse_data(
        self, data_string: str, component: str
    ) -> tuple[float, float, float, str, float]:
        temp_string = re.findall(component, data_string)
        amp = 0.0
        start = 0.0
        end = 0.0
        ramp = "0"
        duration = 0.0
        width = 0.0
        if len(temp_string) == 1:
            pulse_string = temp_string[0]
            amp_temp = re.findall("amplitude=(.*?);", pulse_string)
            amp = float(amp_temp[0])
            start_temp = re.findall("delay=(.*?);", pulse_string)
            start = float(start_temp[0])
            duration_temp = re.findall("duration=(.*?);", pulse_string)
            duration = float(duration_temp[0])
            width_temp = re.findall("pulseWidth=(.*?);", pulse_string)
            width = float(width_temp[0])
            end = start + width
            ramp_temp = re.findall(r"ramp=(.*?);", pulse_string)
            ramp = ramp_temp[0]
        return amp, start, end, ramp, duration

    def find_stim_pulse_data(
        self, data_string: str, component: str
    ) -> tuple[int, float, float]:
        temp_string = re.findall(f"pulseString_{component}=(.*?)state", data_string)
        pulse_width = 0.0
        num_pulses = 0
        pulse_start_index = 0.0
        isi = 0.0
        if len(temp_string) == 1:
            pulse_string = temp_string[0]
            start_temp = re.findall("delay=(.*?);", pulse_string)
            pulse_start_index = float(start_temp[0])
            width_temp = re.findall("pulseWidth=(.*?);", pulse_string)
            pulse_width = float(width_temp[0])
            num_temp = re.findall("numPulses=(.*?);", pulse_string)
            num_pulses = int(num_temp[0])
            isi_temp = re.findall("isi=(.*?);", pulse_string)
            isi = float(isi_temp[0])
        return num_pulses, isi, pulse_start_index

    def has_pulse_data(self, data_string: str, component: str) -> bool:
        """Whether the pulse string of ``component`` describes a command pulse."""
        amp, start, end, _, _ = self.find_pulse_data(
            data_string, f"pulseString_{component}=(.*?)state"
        )
        num_pulses, _, _ = self.find_stim_pulse_data(data_string, component)
        width = end - start
        return num_pulses > 0 or amp != 0 or width > 0 or start > 0

    def find_pulse_component(self, data_string: str, analog_input: int | str) -> str:
        """Find the output channel that describes the acquisition pulses.

        The pulse string of the channel matching the recording input
        ``analog_input`` is used when it describes a command pulse. For
        evoked acquisitions the recording input channel has no command and
        the stimulation is defined on a separate output channel, in that
        case the first stimulation channel found in ``lastLinesUsed`` is
        used.
        """
        component = f"ao{analog_input}"
        try:
            stim_channels = self.find_stim_pulses(data_string)
        except ValueError:
            stim_channels = []
        if stim_channels and not self.has_pulse_data(data_string, component):
            component = stim_channels[0]
        return component

    def build_pulse_segments(
        self,
        amp: float,
        delay: float,
        width: float,
        num_pulses: int,
        isi: float,
        trace_ms: float,
        ramp: bool,
    ) -> list[PulseSegment]:
        """Build the pulse segment list for a ScanImage acquisition.

        Segments are chronological and contiguous. Segment 0 is the
        baseline before the first pulse, segment 1 is the first pulse and
        every following odd indexed segment is the next pulse of a pulse
        train, so paired pulse data has its pulses at segment 1 and
        segment 3.
        """
        seg_type: Literal["step", "ramp"] = "ramp" if ramp else "step"
        segments = [PulseSegment(0.0, max(delay, 0.0), 0.0, "step")]
        for k in range(num_pulses):
            pulse_start = max(delay + k * isi, 0.0)
            pulse_end = min(pulse_start + width, trace_ms)
            segments.append(
                PulseSegment(
                    pulse_start, max(pulse_end - pulse_start, 0.0), amp, seg_type
                )
            )
            if k < num_pulses - 1:
                gap_end = max(delay + (k + 1) * isi, pulse_end)
                segments.append(
                    PulseSegment(pulse_end, max(gap_end - pulse_end, 0.0), 0.0, "step")
                )
        last_end = segments[-1].end
        if last_end < trace_ms:
            segments.append(PulseSegment(last_end, trace_ms - last_end, 0.0, "step"))
        return segments

    def load_scanimage_file(self, path: str | Path) -> AcquisitionData:
        """
        This function takes pathlib.PurePath object or string as the input.
        All the data that is in time is converted to samples.
        """
        acq_dict: dict[str, Any] = {}
        acq_dict["name"] = Path(path).stem
        matfile1 = self.load_mat(path)
        name = next(i for i in matfile1 if "AD" in i)
        acq_dict["acq_number"] = int(name.split("_")[-1])
        acq_dict["array"] = matfile1[name]["data"]
        data_string = matfile1[name]["UserData"]["headerString"]
        acq_dict["epoch"] = int(re.findall(r"epoch=(\D?\d*)", data_string)[0])
        analog_input = matfile1[name]["UserData"]["ai"]
        acq_dict["time_stamp"] = matfile1[name]["timeStamp"]
        acq_dict["_fs"] = int(re.findall(r"inputRate=([0-9]*)", data_string)[0])
        s_r_c = int(acq_dict["_fs"] / 1000)
        trace_ms = acq_dict["array"].size / acq_dict["_fs"] * 1000

        acq_dict["pulse_pattern"] = int(
            re.findall(rf"pulseToUse{analog_input}=(\D?\d*)", data_string)[0]
        )
        component = self.find_pulse_component(data_string, analog_input)
        amp, start, end, ramp, duration = self.find_pulse_data(
            data_string, f"pulseString_{component}=(.*?)state"
        )
        num_pulses, isi, _ = self.find_stim_pulse_data(data_string, component)
        width = end - start if end - start > 0 else duration
        acq_dict["pulse_segments"] = self.build_pulse_segments(
            amp=float(amp),
            delay=float(start),
            width=float(width),
            num_pulses=num_pulses if num_pulses > 0 else 1,
            isi=float(isi),
            trace_ms=trace_ms,
            ramp=bool(int(ramp)),
        )
        acq_dict["acq_type"] = self._epoch_map[int(ramp)]

        rc_amp, rc_start, rc_end, _, _ = self.find_pulse_data(
            data_string, "RCCheck='(.*);'"
        )
        acq_dict["rc_check_pulse_start_index"] = int(rc_start * s_r_c)
        acq_dict["rc_check_pulse_end_index"] = int(rc_end * s_r_c)
        acq_dict["rc_amp"] = float(rc_amp)
        acq_dict["gain"] = 1.0
        acq_dict["offset"] = 0.0
        return AcquisitionData(**acq_dict)

    def set_cycle(self, acquisitions: dict[int, AcquisitionData]):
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

    def load_files(
        self, file_paths: Sequence[Path | str]
    ) -> defaultdict[int, dict[int, AcquisitionData]]:
        acquisitions = {}
        n_files = len(file_paths)
        for count, i in enumerate(file_paths):
            acq_comp = self.load_scanimage_file(i)
            self.callback_func(f"Acquisition {count + 1} of {n_files} loaded")
            acquisitions[int(acq_comp.acq_number)] = acq_comp
        self.set_cycle(acquisitions)
        epoch_dict = self.group_epochs(acquisitions)
        return epoch_dict
