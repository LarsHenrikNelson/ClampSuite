from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from neo.rawio import AxonRawIO
from scipy import signal

from .acquisition_data import AcquisitionData, DigitalPulse, PulseSegment
from .base_loader import BaseLoader


def read_digital_pulses(info: dict, sweep: int, fs: float) -> list[DigitalPulse]:
    """Pulses on the digital outputs of one sweep, from the Clampex epoch table.

    An epoch sets every digital output high, low or to a train. An output that
    stays high over consecutive epochs gives one pulse.

    Args:
        info: Header of the file (``AxonRawIO._axon_info``).
        sweep: Index of the sweep, starting at 0.
        fs: Sampling rate in Hz.
    """
    protocol = info["protocol"]
    tables = info["dictEpochInfoPerDAC"]
    # A disabled output keeps its old pattern in the file.
    if not protocol.get("nDigitalEnable", 0) or not tables:
        return []
    # The digital pattern has no durations; they are those of the active DAC.
    dac = protocol.get("nActiveDACChannel", 0)
    epochs = tables[dac] if dac in tables else next(iter(tables.values()))
    patterns = {i["nEpochNum"]: i for i in info["EpochInfo"]}
    # With alternating outputs every second sweep has its own pattern.
    alternate = protocol.get("nAlternateDigitalOutputState", 0) and sweep % 2 == 1
    prefix = "nAlternateDigital" if alternate else "nDigital"

    high: defaultdict[int, list[list[int]]] = defaultdict(list)
    cursor = 0
    for number in sorted(epochs):
        epoch = epochs[number]
        pattern = patterns.get(number, {})
        length = epoch["lEpochInitDuration"] + epoch["lEpochDurationInc"] * sweep
        end = cursor + length
        for channel in range(16):
            bit = 1 << channel
            if pattern.get(f"{prefix}TrainValue", 0) & bit:
                period, width = epoch["lEpochPulsePeriod"], epoch["lEpochPulseWidth"]
                if period <= 0 or width <= 0:
                    continue
                pulses = [
                    [start, min(start + width, end)]
                    for start in range(cursor, end, period)
                ]
            elif pattern.get(f"{prefix}Value", 0) & bit and length > 0:
                pulses = [[cursor, end]]
            else:
                continue
            for pulse in pulses:
                if high[channel] and high[channel][-1][1] >= pulse[0]:
                    high[channel][-1][1] = pulse[1]
                else:
                    high[channel].append(pulse)
        cursor = end
    output = [
        DigitalPulse(
            start=float(start / fs * 1000),
            duration=float((end - start) / fs * 1000),
            channel=channel,
        )
        for channel, pulses in high.items()
        for start, end in pulses
    ]
    return sorted(output, key=lambda pulse: (pulse.start, pulse.channel))


class ABFLoader(BaseLoader):
    _epoch_map: ClassVar[dict[int, Literal["step", "ramp", "other"]]] = {
        1: "step",
        2: "ramp",
    }

    def __init__(
        self,
        callback_func: Callable = print,
        nchannels: int = 1,
        pulse_data: bool = False,
    ):
        super().__init__(callback_func)
        self.main_channel = 0
        self.secondary_channel: int | None = None
        self.acq_count = 0
        self.epoch_count = 0
        self.cycle_count = 0
        self.nchannels = nchannels
        self.pulse_data = pulse_data

    def load_segment(
        self,
        file,
        segment: int,
        channel_index: None | int = 0,
        offset: int = 0,
    ) -> np.ndarray:
        acq = file.get_analogsignal_chunk(
            block_index=0, seg_index=segment, channel_indexes=channel_index
        )
        if offset > 0:
            acq = acq[offset:-offset]
        return acq

    def process_secondary_channel(self, file: AxonRawIO, segment: int, acq_dict: dict):
        """Find the pulse window from a recorded command channel."""
        channel = self.secondary_channel
        if channel is None:
            raise ValueError("Secondary channel is not set")
        if file.header is None:
            raise ValueError("File header is None")
        temp = self.load_segment(file, segment, channel_index=channel)
        abs_tt = np.abs(np.diff(temp))
        ppeaks, _ = signal.find_peaks(abs_tt)
        threshold = np.mean(abs_tt[ppeaks])
        indexes = np.where(abs_tt > threshold * 3)[0]
        if len(indexes) > 0:
            start = int(indexes[0])
            end = int(indexes[1]) if len(indexes) > 1 else int(temp.size)
        else:
            start = 0
            end = int(temp.size)
        fs = np.asarray(file.header["signal_channels"])[channel][2]
        acq_dict["pulse_segments"] = [
            PulseSegment(0.0, start / fs * 1000, 0.0, "step"),
            PulseSegment(start / fs * 1000, (end - start) / fs * 1000, 0.0, "step"),
            PulseSegment(end / fs * 1000, (temp.size - end) / fs * 1000, 0.0, "step"),
        ]
        acq_dict["acq_type"] = "other"

    def get_units(self, file, channel=0):
        return file._axon_info["listADCInfo"][channel]["ADCChUnits"].decode()

    def pulse_from_epoch(self, file: AxonRawIO, acq_dict: dict[int, dict]):
        """Build the pulse segment list from the Clampex epoch table.

        Every epoch of the first DAC with epoch info becomes one
        ``PulseSegment``. Epoch durations and levels are stored in
        milliseconds and incremented per sweep (acquisition) with the epoch
        increment values. A final baseline segment is added when the epochs
        do not cover the full acquisition.
        """
        epoch_info = file._axon_info["dictEpochInfoPerDAC"]
        dac_key = next(iter(epoch_info.keys()))
        epochs = epoch_info[dac_key]
        epoch_numbers = sorted(epochs.keys())
        if file.header is None:
            raise ValueError("File header is None")
        fs = np.asarray(file.header["signal_channels"])[self.main_channel][2]
        acqs_keys = sorted(acq_dict.keys())
        for sweep, key in enumerate(acqs_keys):
            segments = []
            cursor = 0
            for num in epoch_numbers:
                epoch = epochs[num]
                duration = (
                    epoch["lEpochInitDuration"]
                    + epoch.get("lEpochDurationInc", 0) * sweep
                )
                amp = epoch["fEpochInitLevel"] + epoch.get("fEpochLevelInc", 0) * sweep
                seg_type = self._epoch_map.get(epoch["nEpochType"], "other")
                segments.append(
                    PulseSegment(
                        cursor / fs * 1000,
                        duration / fs * 1000,
                        float(amp),
                        seg_type,
                    )
                )
                cursor += duration
            array_size = acq_dict[key]["array"].size
            if cursor < array_size:
                segments.append(
                    PulseSegment(
                        cursor / fs * 1000,
                        (array_size - cursor) / fs * 1000,
                        0.0,
                        "step",
                    )
                )
            acq_dict[key]["pulse_segments"] = segments
            acq_dict[key]["acq_type"] = (
                segments[1].seg_type if len(segments) > 1 else segments[0].seg_type
            )

    def process_acquisitions(self, file: AxonRawIO) -> dict:
        op_mode = file._axon_info["protocol"]["nOperationMode"]
        dac_info = file._axon_info.get("listDACInfo", [])

        enabled_dacs = []
        for i, dac in enumerate(dac_info):
            enabled = dac.get("nWaveformEnable", 0)
            if enabled:
                enabled_dacs.append(i)

        if op_mode == 5 and dac_info[enabled_dacs[0]]["nWaveformSource"] == 1:
            n_adc = file._axon_info["sections"]["ADCSection"]["llNumEntries"]
            n_samples = file._axon_info["protocol"]["lNumSamplesPerEpisode"] / n_adc
            offset = int(n_samples * 15625 / 10**6)
        else:
            offset = 0
        temp_dict: dict[int, dict[str, Any]] = {}
        if file.header is None:
            raise ValueError("File header is None")
        header = file.header
        channels = np.asarray(header["signal_channels"])
        nacqs = np.asarray(header["nb_segment"])[0]
        filename = Path(file.filename).stem
        t = file._axon_info["rec_datetime"]
        time = t.hour * 3600 + t.minute * 60 + t.second
        for i in range(nacqs):
            acq_dict: dict[str, Any] = {}
            self.acq_count += 1
            acq_dict["acq_number"] = self.acq_count
            acq_dict["time_stamp"] = time + file.segment_t_start(
                block_index=0, seg_index=i
            )
            acq_dict["epoch"] = self.epoch_count
            acq_dict["cycle"] = self.cycle_count
            acq_dict["name"] = f"{filename}_{str(self.acq_count).zfill(3)}"
            acq_dict["acq_type"] = "other"
            acq_dict["pulse_pattern"] = int(i)
            acq_dict["sweep"] = int(i)
            acq_dict["n_sweeps"] = int(nacqs)

            acq_dict["gain"] = channels[self.main_channel][5]
            acq_dict["offset"] = channels[self.main_channel][6]
            acq_dict["array"] = self.load_segment(
                file, i, channel_index=self.main_channel, offset=offset
            )
            acq_dict["rc_check_pulse_start_index"] = acq_dict["array"].size
            acq_dict["rc_check_pulse_end_index"] = acq_dict["array"].size
            acq_dict["rc_amp"] = 0
            acq_dict["_fs"] = channels[self.main_channel][2]
            acq_dict["pulse_segments"] = [
                PulseSegment(
                    0.0,
                    acq_dict["array"].size / acq_dict["_fs"] * 1000,
                    0.0,
                    "step",
                )
            ]
            acq_dict["units"] = self.get_units(file, channel=0)
            acq_dict["digital_pulses"] = read_digital_pulses(
                file._axon_info, i, acq_dict["_fs"]
            )
            temp_dict[self.acq_count] = acq_dict
            self.callback_func(f"Acquisition {i + 1} of {nacqs} from {filename}")
        epoch_info = file._axon_info["dictEpochInfoPerDAC"]
        # With a stimulus file (nWaveformSource 2) the epoch table is not used,
        # but its old content is still in the header.
        if epoch_info and dac_info[next(iter(epoch_info))]["nWaveformSource"] != 2:
            self.pulse_from_epoch(file, temp_dict)
        acqs = {key: AcquisitionData(**val) for key, val in temp_dict.items()}
        return acqs

    def process_data_files(
        self, data_files: list[AxonRawIO]
    ) -> dict[int, AcquisitionData]:
        output_dict = {}
        for file in data_files:
            self.cycle_count += 1
            if file.header is None:
                raise ValueError("File header is None")
            nchans = len(np.asarray(file.header["signal_channels"]))
            if nchans > 1 and self.nchannels > 1:
                self.secondary_channel = 1
            temp = self.process_acquisitions(file)
            output_dict.update(temp)
        return output_dict

    def load_files(
        self, file_paths: Sequence[Path | str]
    ) -> defaultdict[int, dict[int, AcquisitionData]]:
        data_files = []
        self.cycle_count = 0
        self.epoch_count += 1
        files = [Path(i) for i in file_paths]
        files.sort()
        for i in files:
            output = AxonRawIO(i)
            output.parse_header()
            data_files.append(output)
        acquisition_dict: dict[int, AcquisitionData] = self.process_data_files(
            data_files
        )
        output_dict: defaultdict[int, dict[int, AcquisitionData]] = self.group_epochs(
            acquisition_dict
        )
        return output_dict
