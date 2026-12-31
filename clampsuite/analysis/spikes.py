"""Spike detection and measuring shared by the current step and ramp analyses."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from scipy import signal

from ..functions.current_clamp import Spike, ThresholdType, dynamic_baseline_start
from ..functions.utilities import map_keys
from ..loader import AcquisitionData
from .base import BaseAcquisitionAnalysis, BaseEpochAnalysis, ConfigT

PlotOutput = tuple[np.ndarray, np.ndarray]

# Minimum number of pre-peak samples a spike window keeps. For very short
# (fused-burst) inter-spike intervals the window start is pulled back into
# the previous spike's AHP to preserve this much charging context (BUG-37;
# 5 ms is the owner-validated value from the trial on bursting step sweeps).
MIN_SPIKE_WINDOW_MS = 5.0
# Smallest prominence of a spike after the pulse.
REBOUND_PROMINENCE_MV = 10.0


def is_ramp(acq_data: AcquisitionData) -> bool:
    """Whether the first pulse is a current ramp."""
    segments = acq_data.pulse_segments
    return len(segments) > 1 and segments[1].seg_type == "ramp"


class SpikeConfig(Protocol):
    """The settings that spike detection reads."""

    @property
    def min_spike_voltage(self) -> float: ...

    @property
    def velocity_threshold(self) -> float: ...


@dataclass
class SpikeAcquisitionAnalysis(BaseAcquisitionAnalysis):
    """Base class of the analyses that measure the spikes during the first pulse."""

    def __post_init__(self):
        self._spikes: list[Spike] = []
        self._set_pulse_window()

    def _set_pulse_window(self) -> None:
        self._pulse_start = self.acq_data.pulse_start_index
        self._pulse_end = self.acq_data.pulse_end_index

    def _read_trace(self) -> np.ndarray:
        """The preprocessed trace; also updates the pulse window.

        A ``Resample`` preprocessor changes the sampling rate when the trace is
        computed, so the pulse window is only right afterwards.
        """
        acquisition = self.acq_data.acquisition
        self._set_pulse_window()
        return acquisition

    def _create_spikes(
        self, acquisition: np.ndarray, config: SpikeConfig
    ) -> list[Spike]:
        spike_index, _ = signal.find_peaks(
            acquisition[self._pulse_start : self._pulse_end],
            height=config.min_spike_voltage,
            distance=int(2 * (self.acq_data.fs / 1000)),
            prominence=2,
        )

        spike_index += self._pulse_start
        spike_list = []
        end = len(spike_index) - 1
        for index, i in enumerate(spike_index):
            if len(spike_index) == 1:
                start_index = int((i - self._pulse_start) * 0.1) + self._pulse_start
                end_index = self._pulse_end
            elif index == 0:
                start_index = int((i - self._pulse_start) * 0.1) + self._pulse_start
                end_index = spike_index[index + 1]
            elif index == end:
                start_index = dynamic_baseline_start(
                    self.acq_data.acquisition,
                    spike_index[index - 1],
                    i,
                    min_window_samples=int(
                        MIN_SPIKE_WINDOW_MS * self.acq_data.fs / 1000
                    ),
                )
                end_index = self._pulse_end
            else:
                start_index = dynamic_baseline_start(
                    self.acq_data.acquisition,
                    spike_index[index - 1],
                    i,
                    min_window_samples=int(
                        MIN_SPIKE_WINDOW_MS * self.acq_data.fs / 1000
                    ),
                )
                end_index = spike_index[index + 1]
            # A spike sitting on the pulse edge (or a fused inter-spike
            # interval) can leave fewer than the two samples `np.gradient`
            # needs between the window start and the peak; clamp the start so
            # the pre-peak window stays gradable.
            start_index = min(start_index, i - 2)
            spike = Spike(
                self.acq_data.acquisition, start_index, end_index, i, self.acq_data.fs
            )
            spike.find_threshold("percentage")
            spike.find_velocity()
            if spike["max_velocity_mv/ms"] > config.velocity_threshold:
                spike_list.append(spike)
        return spike_list

    def _analyze_spikes(self, spike_list: list[Spike], threshold_method: ThresholdType):
        # Spike windows depend on each other, so the analysis runs in three
        # passes (BUG-40 owner semantics): thresholds never read
        # ``end_index``, window ends read the next spike's threshold, and
        # the measurements read the final windows.
        #
        # Pass 1: the configured threshold for every kept spike. The
        # ``allen_institute`` criterion keeps using the velocities stored at
        # construction time (the previous per-spike loop mixed recomputed
        # and construction-time velocities depending on iteration order).
        for spike in spike_list:
            if threshold_method == "allen_institute":
                thresholds = [i["max_velocity_mv/ms"] for i in spike_list]
                spike.find_threshold(threshold_method, np.mean(thresholds) * 0.05)
            else:
                spike.find_threshold(threshold_method)
        # Pass 2: each spike's window ends at the NEXT spike's threshold, so
        # every window keeps its full AHP excursion (fall, trough and
        # recovery) and ends where the next upstroke passes threshold; the
        # windows may therefore overlap (they extend past the next spike's
        # window start -- owner: "spikes can end after the start of the next
        # spike waveform"). The end is floored at the spike's own inter-spike
        # trough + 1: threshold methods can fire before the previous spike's
        # AHP trough on pulled-back windows (``third_derivative`` does on a
        # 6 ms doublet), which would cut the trough back out of the window
        # (BUG-39). The last kept spike ends at the pulse end, so a
        # detected-but-dropped peak never bounds a window.
        acquisition = self.acq_data.acquisition
        for prev, nxt in zip(spike_list, spike_list[1:]):
            prev_peak = int(prev["peak_index"])
            nxt_peak = int(nxt["peak_index"])
            trough = int(np.argmin(acquisition[prev_peak:nxt_peak])) + prev_peak
            prev.set_end_index(max(int(nxt["threshold_index"]), trough + 1))
        if spike_list:
            spike_list[-1].set_end_index(self._pulse_end)
        # Pass 3: the measurements, on the final windows.
        for spike in spike_list:
            spike.find_width()
            spike.find_auc()
            spike.find_ahp()
            spike.find_velocity()
            spike.find_acceleration()
            spike.prespike_velocity()
        return spike_list

    def _find_rebound_spikes(
        self, acquisition: np.ndarray, min_spike_voltage: float
    ) -> None:
        rebound_spikes, _ = signal.find_peaks(
            acquisition[self._pulse_end :],
            height=min_spike_voltage,
            prominence=REBOUND_PROMINENCE_MV,
        )
        if len(rebound_spikes) > 0:
            self._analysis_variables["rebound_spike"] = len(rebound_spikes)
            self._analysis_variables["rebound_spike_start_index"] = (
                rebound_spikes[0] + self._pulse_end
            )

    def spike_half_widths(self) -> tuple[np.ndarray, np.ndarray]:
        """Get x/y coordinates for plotting spike half-width markers.

        Returns:
            tuple:

            - ``x``: Array of shape ``(2, n)`` giving the left and right
              half-width times (ms) for each of the ``n`` spikes, one
              column per spike (row 0 = left edge, row 1 = right edge).
            - ``y``: Array of shape ``(2, n)`` giving the voltage (mV) at
              the half-width, duplicated across both rows so the pair can
              be plotted as a horizontal line.
        """
        x = (
            np.array([[i["hw_left_index"], i["hw_right_index"]] for i in self._spikes])
            / self.acq_data.s_r_c
        ).T
        y = np.array([[i["hw_mv"], i["hw_mv"]] for i in self._spikes]).T
        return x, y

    def spike_widths(self):
        """Get x/y coordinates for plotting spike width markers.

        Returns:
            tuple:

            - ``x``: Array of shape ``(2, n)`` giving the left and right
              width times (ms) for each of the ``n`` spikes, one
              column per spike (row 0 = left edge, row 1 = right edge).
            - ``y``: Array of shape ``(2, n)`` giving the voltage (mV) at
              the width, duplicated across both rows so the pair can
              be plotted as a horizontal line.
        """
        x = (
            np.array([[i["fw_left_index"], i["fw_right_index"]] for i in self._spikes])
            / self.acq_data.s_r_c
        ).T
        y = np.array([[i["fw_mv"], i["fw_mv"]] for i in self._spikes]).T
        return x, y

    def _get_spike_data(self, key1: str, key2: str | None = None) -> PlotOutput:
        x = np.array([i[key1] for i in self._spikes])
        if len(x) > 0:
            if key2 is None:
                y = self.acq_data.acquisition[x]
            else:
                y = np.array([i[key2] for i in self._spikes])
        else:
            y = np.array([])
        return x / self.acq_data.s_r_c, y

    def peaks(self) -> PlotOutput:
        """Get x/y coordinates for plotting spike peak markers.

        Returns:
            A tuple ``(x, y)`` where:

            - ``x``: Array of shape ``(1,n)`` giving the peak time in ms for each spike.
            - ``y``: Array of shape ``(1,n)`` giving the peak voltage in mV for each
              spike.
        """
        return self._get_spike_data("peak_index")

    def ahps(self) -> PlotOutput:
        """Get x/y coordinates for plotting spike AHP markers.

        Returns:
            A tuple ``(x, y)`` where:

            - ``x``: Array of shape ``(1,n)`` giving the AHP time in ms for each spike.
            - ``y``: Array of shape ``(1,n)`` giving the AHP voltage in mV for each
              spike.
        """
        return self._get_spike_data("ahp_index")

    def thresholds(self) -> PlotOutput:
        return self._get_spike_data("threshold_index")

    def min_velocity(self):
        # x = time (ms) from the index key, y = the velocity value; the
        # arguments were swapped before C8e, which returned the velocity
        # divided by the sample-rate conversion as "x".
        return self._get_spike_data("min_velocity_index", "min_velocity_mv/ms")

    def max_velocity(self):
        return self._get_spike_data("max_velocity_index", "max_velocity_mv/ms")

    def derivative(self) -> PlotOutput:
        return np.arange(
            self.acq_data.acquisition.size
        ) / self.acq_data.s_r_c, -1 * np.gradient(self.acq_data.acquisition)

    def _spike_data(self, output_type: Literal["ms", "samples"] = "ms") -> dict:
        """One array per spike measurement, with the acquisition of every spike."""
        lists = defaultdict(list)
        for spike in self._spikes:
            for key, value in spike.data().items():
                lists[key].append(value)
        n_spikes = len(self._spikes)
        spk_data = {key: np.array(value) for key, value in lists.items()}
        spk_data["spike_number"] = np.arange(n_spikes)
        spk_data["epoch"] = np.array([self.acq_data.epoch] * n_spikes)
        spk_data["acq_number"] = np.array([self.acq_data.acq_number] * n_spikes)
        spk_data["cycle"] = np.array([self.acq_data.cycle] * n_spikes)
        if output_type == "ms":
            for key, value in spk_data.items():
                if "index" in key:
                    spk_data[key] = value / self.acq_data.s_r_c
        return spk_data


@dataclass
class SpikeEpochAnalysis(BaseEpochAnalysis[ConfigT]):
    """Base class with the spike and acquisition tables."""

    def create_raw_data(self):
        """Generates the ``Spike Parameters`` and ``Acq Parameters`` dataframes from
        the raw acquisition data.
        """
        spk_params = []
        acq_params = []
        for value in self.accepted_acquisitions().values():
            acq_data, spk_data = value.data()
            spk_params.append(pd.DataFrame(spk_data))
            acq_params.append(acq_data)
        spk_params = pd.concat(spk_params)
        key_mapping = map_keys(spk_params.columns)
        spk_params = spk_params.rename(columns=key_mapping)

        acq_params = pd.DataFrame(acq_params)
        key_mapping = map_keys(acq_params.columns)
        acq_params = acq_params.rename(columns=key_mapping)
        if not spk_params.empty:
            spk_params["HW (ms)"] = (
                spk_params["HW Right (ms)"] - spk_params["HW Left (ms)"]
            )
            spk_params["FW (ms)"] = (
                spk_params["FW Right (ms)"] - spk_params["FW Left (ms)"]
            )

            spk_params = spk_params.sort_values(
                ["Cycle", "Acq Number", "Spike Number"]
            ).reset_index(drop=True)

        acq_params = acq_params.sort_values(["Cycle", "Acq Number"]).reset_index(
            drop=True
        )

        self.df_dict["Spike Parameters"] = spk_params
        self.df_dict["Acq Parameters"] = acq_params

    def get_acq_features(self):
        """Adds spike data to the ``Acq Parameters`` dataframe. Only the first
        spike is used from ``Spike Parameters``.
        """
        spk_params = self.df_dict["Spike Parameters"]
        spk_params = spk_params[spk_params["Spike Number"] == 0]
        acq = self.df_dict["Acq Parameters"]
        self.df_dict["Acq Parameters"] = acq.merge(
            # The current columns describe the acquisition, not the spike.
            spk_params.drop(
                columns=["Pulse Amp (pA)", "Current (pA)", "Cycle", "Epoch"],
                errors="ignore",
            ),
            on="Acq Number",
            how="left",
        )
