import warnings
from dataclasses import InitVar, dataclass
from typing import Literal

import numpy as np

from ...functions.current_clamp import (
    ThresholdType,
    adaptation_index,
    ai_sfa,
    coefficient_of_variation,
    divisor_sfa,
    local_sfa,
    membrane_time_constant_deltav,
    membrane_time_constant_fit,
    membrane_time_constant_min,
    voltage_sag,
)
from ...functions.curve_fit import DExpDecay, SExpDecay
from ...functions.general import baseline_stability, delta
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition
from ..spikes import SpikeAcquisitionAnalysis

PlotOutput = tuple[np.ndarray, np.ndarray]


@register_acq_config
@dataclass(frozen=True)
class CurrentClampAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration class for current clamp acquisition analysis.

    Attributes:
        min_spike_voltage: Minimum voltage a spike needs to reach
            to be considered a spike.
        threshold_method: Method used to find the spike threshold.
        min_spikes: Deprecated and ignored. Passing it gives a ``FutureWarning``. It
            will be removed in a future release.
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
    min_spikes: InitVar[int | None] = None
    velocity_threshold: float = 0.0
    fit_sag_decay: Literal[0, 1, 2] = 0
    fit_mem_tau: Literal[0, 1, 2] = 0
    fraction_window: tuple[float, float] = (0.5, 1.0)

    def __post_init__(self, min_spikes: int | None):
        if min_spikes is not None:
            warnings.warn(
                "The setting min_spikes of CurrentClampAcquisitionConfig is ignored. "
                "It will be removed in a future release.",
                FutureWarning,
                stacklevel=3,
            )


@register_acquisition
@dataclass
class CurrentClampAcquisition(SpikeAcquisitionAnalysis):
    """Analysis of one current-clamp acquisition with current steps

    Current ramps have their own class, ``RampAcquisition``.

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
        super().__post_init__()
        self._reset_results()

    def _reset_results(self) -> None:
        self._analysis_variables.clear()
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

    def analyze(self, config: CurrentClampAcquisitionConfig | None) -> None:
        """Analyzes the ``AcquisitionData``.

        Args:
            config: Analysis configuration. Default parameters for the config if passed
                as ``None`` are min_spike_voltage=0,
                threshold_method="piecewise",
                velocity_threshold=0.0, fit_sag_decay=0, fit_mem_tau=0,
                fraction_window=(0.5,1.0).
        """
        if config is None:
            config = CurrentClampAcquisitionConfig()
        self._analysis_done()
        # Some results are only stored when they are found.
        self._reset_results()
        acquisition = self._read_trace()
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

        self._find_rebound_spikes(acquisition, config.min_spike_voltage)

    def get_delta_v(
        self,
        acquisition: np.ndarray,
        peaks: np.ndarray | list,
        fraction_window: tuple[float, float],
    ) -> tuple[int, float]:
        """Change in voltage during the pulse, from the baseline.

        Without spikes it is the mean voltage in ``fraction_window``. With spikes it
        is the threshold of the first spike.

        Args:
            acquisition: Voltage trace in mV.
            peaks: Spikes of the pulse. Only used to check if there are any.
            fraction_window: Start and end of the part of the pulse that is
                averaged, as fractions of its length.

        Returns:
            tuple[int, float]: Sample at which the voltage was taken (the start of
            the window or the threshold), and the change in mV.
        """
        if len(peaks) == 0:
            delta_v_index, delta_v = delta(
                acquisition, self._pulse_start, self._pulse_end, fraction_window
            )
        else:
            delta_v_index = self._spikes[0]["threshold_index"]
            delta_v = acquisition[delta_v_index] - self["baseline_mv"]
        return delta_v_index, delta_v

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
        spk_data = self._spike_data(output_type)
        spk_data["pulse_amp_pa"] = np.array(
            [self.acq_data.pulse_amp] * len(self._spikes)
        )

        iei_fit_data = {f"iei_fit_{k}": v for k, v in self.iei_fit().items()}
        acq_data.update(iei_fit_data)

        if output_type == "ms":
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
