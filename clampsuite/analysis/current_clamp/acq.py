from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import signal

from ...functions.current_clamp import (
    Spike,
    ThresholdType,
    adaptation_index,
    ai_sfa,
    coefficient_of_variation,
    divisor_sfa,
    dynamic_baseline_start,
    local_sfa,
    membrane_time_constant_deltav,
    membrane_time_constant_fit,
    membrane_time_constant_min,
    voltage_sag,
)
from ...functions.curve_fit import DExpDecay, SExpDecay
from ...functions.general import baseline_stability, delta
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition

PlotOutput = tuple[np.ndarray, np.ndarray]

# Minimum number of pre-peak samples a spike window keeps. For very short
# (fused-burst) inter-spike intervals the window start is pulled back into
# the previous spike's AHP to preserve this much charging context (BUG-37;
# 5 ms is the owner-validated value from the trial on bursting step sweeps).
MIN_SPIKE_WINDOW_MS = 5.0


@register_acq_config
@dataclass(frozen=True)
class CurrentClampAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration class for current clamp acquisition analysis.

    Attributes:
        min_spike_voltage: Minimum voltage a spike needs to reach
            to be considered a spike.
        threshold_method: Method used to find the spike threshold.
        min_spikes: Minimum number of spikes an acquisition must have to be
            considered a "spiking acquisition". Not used by the current
            analysis pipeline; kept for GUI compatibility.
        velocity_threshold: The velocity in mV/ms a spike needs to achieve to be
            considered a spike.
        fit_sag_decay: An integer indicating what type of exponential decay to fit to
            the voltage sag decay. Use 0 if you do not want to fit a decay.
        fit_mem_tau: An integer indicating what type of exponential to fit to the
            membrane charging transient. Use 0 if you do not want to fit the
            transient.
        fraction_window: A tuple containing the start and end *fraction* of the
            pulse injection that you want to get the delta V from. ``start=0.5`` and
            ``end=1.0`` with a pulse of 1 ms will go from 0.5 ms to 1 ms.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "current_clamp"

    min_spike_voltage: float = 0
    threshold_method: ThresholdType = "piecewise"
    min_spikes: int = 1
    velocity_threshold: float = 0.0
    fit_sag_decay: Literal[0, 1, 2] = 0
    fit_mem_tau: Literal[0, 1, 2] = 0
    fraction_window: tuple[float, float] = (0.5, 1.0)


@register_acquisition
@dataclass
class CurrentClampAcquisition(BaseAcquisitionAnalysis):
    """Current clamp acquisition analysis class

    Attributes:
        acq_data: Raw acquisition data and metadata (inherited from
            ``BaseAcquisitionAnalysis``), including pulse timing and
            sampling rate.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "current_clamp"

    def __post_init__(self):
        pulse_start = self.acq_data.pulse_start_index
        pulse_end = self.acq_data.pulse_end_index
        self._pulse_end = pulse_end
        self._pulse_start = pulse_start

        self._analysis_variables["baseline_mv"] = np.nan
        self._analysis_variables["delta_v_mv"] = np.nan
        self._analysis_variables["delta_v_index"] = np.nan
        self._analysis_variables["freq_hz"] = 0.0
        self._analysis_variables["mem_tau_min_index"] = np.nan
        self._analysis_variables["mem_tau_deltav_index"] = np.nan
        self._analysis_variables["sag_mv"] = np.nan
        self._analysis_variables["sag_index"] = np.nan
        self._analysis_variables["baseline_stability"] = np.nan
        self._analysis_variables["rebound_spike"] = 0
        self._analysis_variables["local_sfa"] = np.nan
        self._analysis_variables["divisor_sfa"] = np.nan
        self._analysis_variables["ai_sfa"] = np.nan
        self._analysis_variables["adaptation"] = np.nan
        self._analysis_variables["coefficient_of_variation"] = np.nan
        self._analysis_variables["sag_fit"] = None
        self._analysis_variables["mem_tau_fit"] = None

        # for i in SPIKE_PARAMS:
        #     self._analysis_variables[i] = np.array([])
        self._spikes = []

    def analyze(self, config: CurrentClampAcquisitionConfig | None) -> None:
        """Analyzes the ``AcquisitionData``.

        Args:
            config: Analysis configuration. Default parameters for the config if passed
                as ``None`` are min_spike_voltage=0,
                threshold_method="piecewise", min_spikes=1,
                velocity_threshold=0.0, fit_sag_decay=0, fit_mem_tau=0,
                fraction_window=(0.5,1.0).
        """
        if config is None:
            config = CurrentClampAcquisitionConfig()
        # Analysis functions
        self._analysis_done()
        acquisition = self.acq_data.acquisition
        self["baseline_mv"] = np.mean(acquisition[: self._pulse_start])

        spike_list = self._create_spikes(acquisition, config)
        self._spikes = self._analyze_spikes(spike_list, config.threshold_method)

        self["freq_hz"] = len(self._spikes) / (
            (self._pulse_end - self._pulse_start) / self.acq_data.fs
        )

        spike_times = (
            np.array([i["peak_index"] for i in self._spikes]) / self.acq_data.fs
        )
        self["local_sfa"] = local_sfa(spike_times)
        self["divisor_sfa"] = divisor_sfa(spike_times)
        self["ai_sfa"] = ai_sfa(spike_times)
        self["adaptation"] = adaptation_index(spike_times)
        self["coefficient_of_variation"] = coefficient_of_variation(spike_times)

        delta_v_index, delta_v_mv = self.get_delta_v(
            acquisition, self._spikes, config.fraction_window
        )
        self["delta_v_mv"] = delta_v_mv
        self["delta_v_index"] = delta_v_index

        if self.acq_data.pulse_amp < 0:
            self._analysis_variables.update(
                voltage_sag(acquisition, self._pulse_start, self._pulse_end)
            )
            # `sag_mv` (the sag size) is what the `sag()` plot line and the
            # output tables expect; `voltage_sag` only provides the peak
            # deflection it is derived from.
            self["sag_mv"] = self._sag()
            if config.fit_sag_decay > 0:
                index = self._analysis_variables["sag_index"]
                x_temp = np.arange(0, self._pulse_end - index) / self.acq_data.s_r_c
                if config.fit_sag_decay == 1:
                    temp_output = SExpDecay()

                else:
                    temp_output = DExpDecay()
                temp_output.fit(x_temp, acquisition[index : self._pulse_end])
                # A failed fit keeps NaN parameters; storing it would make
                # `sag_decay()` raise on `predict()` (curve_fit's failed-fit
                # contract), so only successful fits are kept.
                if temp_output._fit_success:
                    self._analysis_variables["sag_fit"] = temp_output

        if self._analysis_variables["delta_v_mv"] < 0 and self.acq_data.pulse_amp < 0:
            self._analysis_variables["mem_tau_deltav_index"] = (
                membrane_time_constant_deltav(
                    acquisition,
                    self._analysis_variables["delta_v_mv"],
                    self._pulse_start,
                )
            )
            self._analysis_variables["mem_tau_min_index"] = membrane_time_constant_min(
                acquisition,
                self._pulse_start,
            )
            if config.fit_mem_tau > 0:
                fit = membrane_time_constant_fit(
                    acquisition,
                    self._pulse_start,
                    int(self._analysis_variables["sag_index"]),
                    self.acq_data.s_r_c,
                    self._analysis_variables["mem_tau_min_index"],
                    double=config.fit_mem_tau == 2,
                )
                # A failed fit keeps NaN parameters; storing it would make
                # the plot helper raise on predict() and put all-NaN
                # mem_tau_fit_* columns in data() (the sag-fit contract).
                if fit._fit_success:
                    self._analysis_variables["mem_tau_fit"] = fit

        self._analysis_variables["baseline_stability"] = baseline_stability(
            acquisition, self._pulse_start, self._pulse_end
        )

        rebound_spikes, _ = signal.find_peaks(
            acquisition[self._pulse_end :],
            height=config.min_spike_voltage,
            prominence=int(1 * self.acq_data.s_r_c),
        )
        if len(rebound_spikes) > 0:
            self._analysis_variables["rebound_spike"] = len(rebound_spikes)
            self._analysis_variables["rebound_spike_start_index"] = (
                rebound_spikes[0] + self._pulse_end
            )

    def _create_spikes(self, acquisition, config):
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

    def get_delta_v(
        self,
        acquisition: np.ndarray,
        peaks: np.ndarray | list,
        fraction_window: tuple[float, float],
    ) -> tuple[int, float]:
        """This function finds the delta-v for a pulse. It simply takes the mean
        value from the pulse start to end for pulses without spikes. For
        pulses with spikes it takes the mode of the moving mean.

        Args:
            acquisition (np.ndarray): _description_
            peaks (np.ndarray | list): _description_
            fraction_window (tuple[float, float]): _description_

        Returns:
            tuple[int, float]: _description_
        """
        if len(peaks) == 0:
            delta_v_index, delta_v = delta(
                acquisition, self._pulse_start, self._pulse_end, fraction_window
            )
        else:
            delta_v_index = self._spikes[0]["threshold_index"]
            delta_v = acquisition[delta_v_index] - self["baseline_mv"]
        return delta_v_index, delta_v

    @property
    def is_ramp(self) -> bool:
        """Whether the first pulse is a current ramp."""
        segments = self.acq_data.pulse_segments
        return len(segments) > 1 and segments[1].seg_type == "ramp"

    def first_spike_current(self) -> float:
        """Injected current (pA) at the threshold of the first spike.

        For a step this is the pulse amplitude. A ramp rises linearly from the
        level before it (not always 0 pA) to its final level, so the current is
        interpolated. NaN when there are no spikes.
        """
        if not self._spikes:
            return np.nan
        if not self.is_ramp:
            return self.acq_data.pulse_amp
        before, ramp = self.acq_data.pulse_segments[:2]
        threshold = self._spikes[0]["threshold_index"]
        fraction = (threshold - self._pulse_start) / (
            self._pulse_end - self._pulse_start
        )
        return float(before.amp + (ramp.amp - before.amp) * fraction)

    def spike_half_widths(self) -> tuple[np.ndarray, np.ndarray]:
        """Get x/y coordinates for plotting spike half-width markers.

        Returns:
            tuple:

            - ``x``: Array of shape ``(2, n)`` giving the left and right
            half-width times (s) for each of the ``n`` spikes, one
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
            width times (s) for each of the ``n`` spikes, one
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

    def sag(self) -> PlotOutput:
        """Get x/y coordinates for plotting the acquisition voltage sag size. The line
        goes from the steady state to the sag level. The line is centered at the
        maximum voltage sag.

        Returns:
            A tuple ``(x, y)`` where:
            - ``x``: Array of shape ``(1,n)`` giving the voltage sag time in ms.
            - ``y``: Array of shape ``(1,n)`` giving the voltage sag in mV.
        """
        sag = self["sag_mv"]
        x = self["sag_index"] / self.acq_data.s_r_c
        delta = self["baseline_mv"] + self["delta_v_mv"]
        y = np.array([delta, delta + sag])
        x = np.array([x, x])
        return x, y

    def sag_decay(self) -> PlotOutput:
        """Get x/y arrays for plotting the acquisition sag decay.

        Returns:
            A tuple ``(x, y)`` where:
            - ``x``: Array of shape ``(1,n)`` giving the voltage sag time in ms.
            - ``y``: Array of shape ``(1,n)`` giving the voltage sag in mV.
        """
        if self["sag_fit"] is not None:
            start = self["sag_index"]
            fit_object = self["sag_fit"]
            end = self._pulse_end
            x = np.arange(0, end - start)
            y = fit_object.predict(x / self.acq_data.s_r_c)
            x = (x + start) / self.acq_data.s_r_c
        else:
            x = np.array([])
            y = np.array([])
        return x, y

    def mem_tau_fit_curve(self) -> PlotOutput:
        """Get x/y arrays for plotting the fitted membrane charging curve.

        Returns:
            A tuple ``(x, y)`` where:

            - ``x``: Array of shape ``(1,n)`` giving the fit times in ms
            (absolute, from the acquisition start).
            - ``y``: Array of shape ``(1,n)`` giving the fitted voltage in
            mV over the charging window.
        """
        if self["mem_tau_fit"] is not None:
            start = self._pulse_start
            end = int(self["sag_index"])
            x = np.arange(0, end - start)
            y = self["mem_tau_fit"].predict(x / self.acq_data.s_r_c)
            x = (x + start) / self.acq_data.s_r_c
        else:
            x = np.array([])
            y = np.array([])
        return x, y

    def delta_v(self) -> PlotOutput:
        """Get x/y coordinates for plotting the acquisition delta V size. The line
        goes from the baseline to the steady state. The line is centered start of the
        steady state.

        Returns:
            A tuple ``(x, y)`` where:
            - ``x``: Array of shape ``(1,n)`` giving the voltage sag time in ms.
            - ``y``: Array of shape ``(1,n)`` giving the voltage sag in mV.
        """
        b = self["baseline_mv"]
        delta = self["delta_v_mv"]
        delta_index = self["delta_v_index"]
        y = np.array([b, b + delta])
        x = np.array([delta_index, delta_index]) / self.acq_data.s_r_c
        return x, y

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

    def iei_fit(self) -> dict[str, float]:
        if len(self._spikes) > 3:
            fit = SExpDecay()
            spike_peaks = (
                np.array([i["peak_index"] for i in self._spikes]) / self.acq_data.fs
            )
            ieis = np.diff(spike_peaks)

            params = fit.fit(
                np.arange(len(ieis)) + 1,
                1 / ieis,
            )
            return params._asdict()
        else:
            return SExpDecay()._create_nan_result()._asdict()

    def _steady_state(self):
        if np.isnan(self._analysis_variables["baseline_mv"]):
            return np.nan
        return (
            self._analysis_variables["delta_v_mv"]
            + self._analysis_variables["baseline_mv"]
        )

    def sag_ratio(
        self, sag_type: Literal["steady_state", "peak_deflection"] = "peak_deflection"
    ):
        if self.acq_data.pulse_amp < 0:
            if sag_type == "steady_state":
                return self._sag() / self._analysis_variables["delta_v_mv"]
            elif sag_type == "peak_deflection":
                return self._sag() / self._analysis_variables["peak_deflection_mv"]
        else:
            return np.nan

    def _sag(self):
        if self.acq_data.pulse_amp < 0:
            return (
                self._analysis_variables["peak_deflection_mv"]
                - self._analysis_variables["delta_v_mv"]
            )
        else:
            return np.nan

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        acq_data = self._analysis_variables.copy()
        acq_data["epoch"] = self.acq_data.epoch
        if self.acq_data.pulse_amp < 0:
            acq_data["peak_deflection_sag_ratio"] = self.sag_ratio("peak_deflection")
            acq_data["steady_state_sag_ratio"] = self.sag_ratio("steady_state")
            acq_data["sag_mv"] = self._sag()
        else:
            acq_data["steady_state_sag_ratio"] = np.nan
            acq_data["peak_deflection_sag_ratio"] = np.nan
            acq_data["sag_mv"] = np.nan
        spk_data = defaultdict(list)
        for spike in self._spikes:
            sdata = spike.data()
            for key, value in sdata.items():
                spk_data[key].append(value)
        n_spikes = len(self._spikes)
        spk_data = {key: np.array(value) for key, value in spk_data.items()}
        spk_data["spike_number"] = np.arange(n_spikes)
        spk_data["epoch"] = np.array([self.acq_data.epoch] * n_spikes)
        spk_data["acq_number"] = np.array([self.acq_data.acq_number] * n_spikes)
        spk_data["cycle"] = np.array([self.acq_data.cycle] * n_spikes)
        spk_data["pulse_amp_pa"] = np.array([self.acq_data.pulse_amp] * n_spikes)

        iei_fit_data = {f"iei_fit_{k}": v for k, v in self.iei_fit().items()}
        acq_data.update(iei_fit_data)

        if output_type == "ms":
            for key, value in spk_data.items():
                if "index" in key:
                    spk_data[key] = value / self.acq_data.s_r_c

            for key, value in acq_data.items():
                if "index" in key:
                    acq_data[key] = value / self.acq_data.s_r_c

        sag_fit_data = acq_data.pop("sag_fit")
        if sag_fit_data is not None:
            sag_fit_data = sag_fit_data.params._asdict()
            sag_fit_data = {f"sag_fit_{k}": v for k, v in sag_fit_data.items()}
            acq_data.update(sag_fit_data)

        mem_tau_fit = acq_data.pop("mem_tau_fit")
        if mem_tau_fit is not None:
            mem_tau_fit_data = mem_tau_fit.params._asdict()
            mem_tau_fit_data = {
                f"mem_tau_fit_{k}": v for k, v in mem_tau_fit_data.items()
            }
            acq_data.update(mem_tau_fit_data)

        acq_data["epoch"] = self.acq_data.epoch
        acq_data["acq_number"] = self.acq_data.acq_number
        acq_data["cycle"] = self.acq_data.cycle
        acq_data["pulse_amp_pa"] = self.acq_data.pulse_amp

        if format_keys:
            key_mapper = map_keys(acq_data.keys())
            acq_data = {key_mapper[k]: v for k, v in acq_data.items()}
            key_mapper = map_keys(spk_data.keys())
            spk_data = {key_mapper[k]: v for k, v in spk_data.items()}
        return acq_data, spk_data
