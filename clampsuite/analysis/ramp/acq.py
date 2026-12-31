from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...functions.current_clamp import ThresholdType, membrane_time_constant_fit
from ...functions.curve_fit import DExpDecay, SExpDecay, fit_iv
from ...functions.general import baseline_stability
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition
from ..spikes import PlotOutput, SpikeAcquisitionAnalysis

# Skipped after the end of the ramp before the decay is fitted.
TAU_FIT_DELAY_MS = 1.0
# Width of the bins of the I-V curve in the tables.
IV_BIN_MS = 1.0


@register_acq_config
@dataclass(frozen=True)
class RampAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration class for the analysis of a current ramp.

    Attributes:
        min_spike_voltage: Minimum voltage a spike needs to reach
            to be considered a spike.
        threshold_method: Method used to find the spike threshold.
        velocity_threshold: The velocity in mV/ms a spike needs to achieve to be
            considered a spike.
        iv_start: Lowest current (pA) of the range used to fit the resistance.
        iv_end: Highest current (pA) of the range used to fit the resistance.
            When both are ``None``, the first half of the current between the
            start of the ramp and the first spike (or the end of a ramp without
            spikes) is used, which stays away from the nonlinear part close to
            threshold. When only one is ``None``, that side has no limit. The fit
            never includes the trace after the first spike.
        tau_window: Longest part of the trace after the ramp (ms) used to fit the
            membrane time constant.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "ramp"

    min_spike_voltage: float = 0
    threshold_method: ThresholdType = "piecewise"
    velocity_threshold: float = 0.0
    iv_start: float | None = None
    iv_end: float | None = None
    tau_window: float = 200.0


@register_acquisition
@dataclass
class RampAcquisition(SpikeAcquisitionAnalysis):
    """Analysis of one acquisition with a current ramp

    The current rises (or falls) linearly from the level before the ramp, which is
    not always 0 pA, to its final level.

    - **Rheobase** is the current at the threshold of the first spike. It is only a
      rheobase when the ramp starts well below threshold.
    - **Firing rate** is 1 / inter-spike interval, at the current in the middle of
      the interval. It differs from the F-I curve of current steps, because the
      cell adapts during the ramp.
    - **Resistance** is the slope of voltage against current.

    **Ramp speed.** The voltage lags behind the current, because a part of the
    current charges the membrane instead of crossing it. In the steady, linear part
    of the ramp this part is ``speed * tau``, reported as the lag in pA. Rheobase
    is too high by about as much and is not corrected. The lag is an estimate for
    the subthreshold part: close to threshold the voltage accelerates and the
    relation no longer holds. A very slow ramp has another problem: sodium channels
    can inactivate on the way to threshold, which raises the threshold, and the
    recording has more time to drift.

    **Tau** is fitted to the decay after the ramp. After a ramp with spikes it can be
    too low, and the lag with it, probably because conductances are still open. It is
    NaN when a spike follows the ramp or when the decay cannot be fitted.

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
        return "ramp"

    def __post_init__(self):
        super().__post_init__()
        self._tau_fit: SExpDecay | DExpDecay | None = None
        before, ramp = self.acq_data.pulse_segments[:2]
        self._start_pa = before.amp
        self._end_pa = ramp.amp
        self._analysis_variables.update(self._empty_results())

    def _empty_results(self) -> dict:
        duration = self.acq_data.pulse_segments[1].duration / 1000
        speed = (self._end_pa - self._start_pa) / duration if duration > 0 else np.nan
        return {
            "ramp_start_pa": self._start_pa,
            "ramp_end_pa": self._end_pa,
            "ramp_speed_pa/s": speed,
            "baseline_mv": np.nan,
            "rheobase_pa": np.nan,
            "mem_tau_ms": np.nan,
            "mem_tau_r2": np.nan,
            "lag_pa": np.nan,
            "resistance_mohm": np.nan,
            "iv_intercept_mv": np.nan,
            "iv_start_pa": np.nan,
            "iv_end_pa": np.nan,
            "spike_count": 0,
            "mean_rate_hz": np.nan,
            "baseline_stability": np.nan,
            "rebound_spike": 0,
            "rebound_spike_start_index": np.nan,
        }

    def analyze(self, config: RampAcquisitionConfig | None) -> None:
        """Analyzes the ``AcquisitionData``.

        Args:
            config: Analysis configuration. ``None`` uses the default settings of
                ``RampAcquisitionConfig``.
        """
        if config is None:
            config = RampAcquisitionConfig()
        self._analysis_done()
        self._analysis_variables.update(self._empty_results())
        self._tau_fit = None
        acquisition = self._read_trace()
        self["baseline_mv"] = np.mean(acquisition[: self._pulse_start])
        self["baseline_stability"] = baseline_stability(
            acquisition, self._pulse_start, self._pulse_end
        )

        spike_list = self._create_spikes(acquisition, config)
        self._spikes = self._analyze_spikes(spike_list, config.threshold_method)
        self._find_rebound_spikes(acquisition, config.min_spike_voltage)

        self["spike_count"] = len(self._spikes)
        if self._spikes:
            self["rheobase_pa"] = float(
                self.current_at(self._spikes[0]["threshold_index"])
            )
        if len(self._spikes) > 1:
            first, last = (self._spikes[i]["peak_index"] for i in (0, -1))
            self["mean_rate_hz"] = (
                (len(self._spikes) - 1) / (last - first) * self.acq_data.fs
            )
        self._fit_resistance(config)
        if self["rebound_spike"] == 0:
            self._fit_tau(acquisition, config.tau_window)
        self["lag_pa"] = abs(self["ramp_speed_pa/s"]) * self["mem_tau_ms"] / 1000

    def current_at(self, index):
        """Injected current (pA) at a sample, or an array of samples, of the ramp."""
        fraction = (index - self._pulse_start) / (self._pulse_end - self._pulse_start)
        return self._start_pa + (self._end_pa - self._start_pa) * fraction

    def iv_curve(self) -> PlotOutput:
        """Voltage against current from the ramp start to the first spike.

        A ramp without spikes is used completely.

        Returns:
            A tuple ``(x, y)`` with the current in pA and the voltage in mV of
            every sample.
        """
        stop = self._pulse_end
        if self._spikes:
            stop = int(self._spikes[0]["threshold_index"])
        voltage = self.acq_data.acquisition[self._pulse_start : stop]
        current = self.current_at(np.arange(voltage.size) + self._pulse_start)
        return current, voltage

    def _fit_resistance(self, config: RampAcquisitionConfig) -> None:
        current, voltage = self.iv_curve()
        if current.size == 0:
            return
        start, end = config.iv_start, config.iv_end
        if start is None and end is None:
            middle = (current[0] + current[-1]) / 2
            start, end = sorted((current[0], middle))
        used = np.ones(current.size, dtype=bool)
        if start is not None:
            used &= current >= start
        if end is not None:
            used &= current <= end
        fit = fit_iv(current[used], voltage[used])
        if np.isnan(fit.slope):
            return
        self["resistance_mohm"] = fit.membrane_resistance
        self["iv_intercept_mv"] = fit.intercept
        # The range that was really used: a spike can end it early.
        self["iv_start_pa"] = current[used].min()
        self["iv_end_pa"] = current[used].max()

    def _fit_tau(self, acquisition: np.ndarray, window: float) -> None:
        """Fit the decay after the ramp, up to the next pulse at most."""
        s_r_c = self.acq_data.s_r_c
        start = self._pulse_end + int(TAU_FIT_DELAY_MS * s_r_c)
        end = min(start + int(window * s_r_c), acquisition.size)
        if len(self.acq_data.pulse_segments) > 3:
            end = min(end, self.acq_data.pulse_indices(3)[0])
        decay = acquisition[start:end]
        if decay.size < 2:
            return
        # First sample below 1/e of the decay as the starting value.
        remaining = np.abs(decay - decay[-1])
        guess = int(np.argmax(remaining <= remaining[0] / np.e))
        fit = membrane_time_constant_fit(acquisition, start, end, s_r_c, guess)
        time = np.arange(decay.size) / s_r_c
        # The fit limits tau to the window. A tau at the limit was not measured.
        if not fit._fit_success or not 0 < fit.params.tau < 0.99 * time[-1]:
            return
        fit.compute_model_metrics(time, decay)
        self._tau_fit = fit
        self["mem_tau_ms"] = fit.params.tau
        self["mem_tau_r2"] = fit._model_metrics.r2

    def tau_fit_curve(self) -> PlotOutput:
        """Get x/y arrays for plotting the fitted decay after the ramp.

        Returns:
            A tuple ``(x, y)`` with the time in ms from the acquisition start and
            the fitted voltage in mV, over five time constants at most. Both are
            empty without a fit.
        """
        if self._tau_fit is None:
            return np.array([]), np.array([])
        s_r_c = self.acq_data.s_r_c
        start = self._pulse_end + int(TAU_FIT_DELAY_MS * s_r_c)
        size = min(
            int(5 * self["mem_tau_ms"] * s_r_c), self.acq_data.acquisition.size - start
        )
        x = np.arange(size) / s_r_c
        return x + start / s_r_c, self._tau_fit.predict(x)

    def firing_rate(self) -> dict[str, np.ndarray]:
        """The firing rate of every inter-spike interval.

        Returns:
            dict: ``interval`` (0 is between the first two spikes), ``time_ms`` and
            ``current_pa`` in the middle of the interval, and ``rate_hz``
            (1 / interval).
        """
        peaks = np.array([i["peak_index"] for i in self._spikes], dtype=float)
        middle = (peaks[1:] + peaks[:-1]) / 2
        return {
            "interval": np.arange(middle.size),
            "time_ms": middle / self.acq_data.s_r_c,
            "current_pa": self.current_at(middle),
            "rate_hz": self.acq_data.fs / np.diff(peaks),
        }

    def iv_data(self) -> dict[str, np.ndarray]:
        """:meth:`iv_curve` averaged in bins of 1 ms, for the tables."""
        size = max(int(IV_BIN_MS * self.acq_data.s_r_c), 1)
        current, voltage = (
            values[: values.size // size * size].reshape(-1, size).mean(axis=1)
            for values in self.iv_curve()
        )
        return {"current_pa": current, "voltage_mv": voltage}

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        """Returns the measurements of the acquisition and of its spikes.

        Args:
            output_type: Unit of the times.
            format_keys: Convert the keys to display names.

        Returns:
            tuple[dict, dict]: Acquisition values, and one array per spike
            measurement. ``current_pa`` is the current at the spike's threshold.
        """
        acq_data = self._analysis_variables.copy()
        acq_data["epoch"] = self.acq_data.epoch
        acq_data["acq_number"] = self.acq_data.acq_number
        acq_data["cycle"] = self.acq_data.cycle
        if output_type == "ms":
            acq_data["rebound_spike_start_index"] /= self.acq_data.s_r_c
        spk_data = self._spike_data(output_type)
        spk_data["current_pa"] = self.current_at(
            np.array([i["threshold_index"] for i in self._spikes], dtype=float)
        )
        if format_keys:
            acq_data = {map_keys([k])[k]: v for k, v in acq_data.items()}
            spk_data = {map_keys([k])[k]: v for k, v in spk_data.items()}
        return acq_data, spk_data
