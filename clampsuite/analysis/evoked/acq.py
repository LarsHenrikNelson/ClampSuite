from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...functions.evoked_psc import (
    Direction,
    EvokedPSC,
    EvokedResponse,
    PeakStatistic,
)
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig, PlotOutput
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class EvokedPSCAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration for evoked PSC acquisition analysis.

    The same settings serve optical and electrical stimulation. Set
    ``artifact_window`` so that it covers the stimulus artifact but ends before the
    response starts; without an artifact it can be 0. A low-pass filter spreads an
    artifact in time, so filtered traces need a longer window.

    Attributes:
        pulse_starts: Start of every pulse in ms. ``None`` uses the digital output
            pulses of the acquisition (ABF files), or else its command pulses. Set
            it for ABF files whose stimulator was triggered in another way: their
            command is that of the amplifier.
        digital_channel: Digital output that triggers the stimulus. Only needed when
            more than one has pulses, e.g. a camera and a light.
        direction: ``"negative"`` for inward and ``"positive"`` for outward
            currents. ``"auto"`` uses the largest deflection of each acquisition;
            set the direction when acquisitions can have no response at all.
        baseline_window: Length of the baseline before the first pulse in ms.
        artifact_window: Time after each pulse start that is ignored, in ms.
        peak_window: Start and end of the peak search after each pulse in ms. The
            search always stops at the next pulse.
        peak_statistic: ``"max"`` finds the peak. ``"mean"`` and ``"median"`` use the
            whole window, e.g. (45, 55) for an NMDA current after an AMPA current.
        peak_average: Length around the peak that is averaged in ms.
        failure_threshold: A response is a failure when its amplitude is not above
            this many standard deviations of the baseline noise.
        subtract_tail: Measure each response above the extrapolated decay of the
            earlier ones. ``False`` measures it above the baseline.
        charge_window: Time after each pulse start to integrate in ms. ``None`` uses
            the shortest time between two pulses, or the rest of the trace when
            there is only one pulse.
        curve_fit_decay: Number of exponentials of the decay fit; 0 for no fit.
    """

    pulse_starts: tuple[float, ...] | None = None
    digital_channel: int | None = None
    direction: Literal["auto", "negative", "positive"] = "auto"
    baseline_window: int | float = 50
    artifact_window: int | float = 1
    peak_window: tuple[float, float] = (0, 100)
    peak_statistic: PeakStatistic = "max"
    peak_average: int | float = 0.5
    failure_threshold: int | float = 4
    subtract_tail: bool = True
    charge_window: int | float | None = None
    curve_fit_decay: Literal[0, 1, 2] = 1

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"


@register_acquisition
@dataclass
class EvokedPSCAcquisition(BaseAcquisitionAnalysis):
    """Evoked PSC acquisition analysis class.

    Measures the response to every pulse, see
    :class:`~clampsuite.functions.evoked_psc.EvokedPSC`.
    """

    def __post_init__(self):
        self._result: EvokedPSC | None = None

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"

    def analyze(self, config: EvokedPSCAcquisitionConfig | None = None) -> None:
        """Measure the response to every pulse.

        Args:
            config: Analysis parameters; ``None`` uses the defaults.

        Raises:
            ValueError: If there are no pulses, or if they do not fit the trace or
                the peak window.
        """
        if config is None:
            config = EvokedPSCAcquisitionConfig()
        # Read first: it updates the sampling rate when a preprocessor resamples.
        trace = self.acq_data.acquisition
        direction: Direction | None = (
            None if config.direction == "auto" else config.direction
        )
        try:
            result = EvokedPSC(
                data=trace,
                sample_rate=self.acq_data.fs,
                pulse_starts=self._pulse_starts(config),
                direction=direction,
                baseline_window=config.baseline_window,
                artifact_window=config.artifact_window,
                peak_window=config.peak_window,
                peak_statistic=config.peak_statistic,
                peak_average=config.peak_average,
                failure_threshold=config.failure_threshold,
                subtract_tail=config.subtract_tail,
                charge_window=config.charge_window,
                curve_fit_decay=config.curve_fit_decay,
            )
            result.analyze()
        except ValueError as err:
            raise ValueError(f"Acquisition {self.acq_data.acq_number}: {err}") from err
        self._analysis_done()
        self._result = result

    def _pulse_starts(self, config: EvokedPSCAcquisitionConfig) -> list[float]:
        if config.pulse_starts is not None:
            return list(config.pulse_starts)
        pulses = self.acq_data.digital_pulses
        channels = sorted({pulse.channel for pulse in pulses})
        channel = config.digital_channel
        if channel is None and len(channels) > 1:
            raise ValueError(
                f"digital outputs {channels} all have pulses, set digital_channel"
            )
        if channel is not None and channel not in channels:
            raise ValueError(f"digital output {channel} has no pulses, only {channels}")
        if channels:
            return [p.start for p in pulses if channel is None or p.channel == channel]
        # Odd segments are the pulses, see ``PulseSegment``.
        starts = [s.start for s in self.acq_data.pulse_segments[1::2] if s.amp != 0]
        if not starts:
            raise ValueError("no stimulation pulses found, set pulse_starts")
        return starts

    def _analyzed(self) -> EvokedPSC:
        if self._result is None:
            raise ValueError("No results. Run analysis first.")
        return self._result

    def responses(self) -> list[EvokedResponse]:
        """The response to every pulse, in the order of the pulses."""
        return list(self._analyzed().responses)

    def peaks(self) -> PlotOutput:
        """Time (ms) and value of the peak after every pulse, failures included."""
        result = self._analyzed()
        x = np.array([r.peak_index for r in result.responses])
        height = np.array([r.amplitude + r.tail for r in result.responses])
        return x / result.s_r_c, height * result.sign + result.baseline

    def onsets(self) -> PlotOutput:
        """Time (ms) and value of the onset of every response with an onset."""
        result = self._analyzed()
        x = np.array([r.onset_index for r in result.responses])
        x = x[~np.isnan(x)]
        y = np.interp(x, np.arange(result.data.size), result.tail())
        return x / result.s_r_c, y

    def tail(self) -> PlotOutput:
        """Time (ms) and level that the responses are measured from: the baseline,
        then the extrapolated decay of the earlier responses.
        """
        result = self._analyzed()
        return np.arange(result.data.size) / result.s_r_c, result.tail()

    def decay_fits(self) -> list[PlotOutput]:
        """Time (ms) and value of every successful decay fit."""
        result = self._analyzed()
        fits = [result.decay(r) for r in result.responses if r.decay_fit is not None]
        return [(x / result.s_r_c, y) for x, y in fits]

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        """Measurements of the acquisition and of every pulse.

        Amplitudes, charges and rise rates are positive in the direction of the
        response.

        Args:
            output_type: Unit of the times. ``"samples"`` also changes ``_ms`` in
                their names to ``_samples``; rates and charges keep their units.
            format_keys: Return the column names of the tables.

        Returns:
            tuple[dict, dict]: One value per key for the acquisition, and one array
            per key, with a value per pulse, for the pulses.
        """
        result = self._analyzed()
        s_r_c = result.s_r_c
        responses = result.responses
        first = responses[0]
        amplitudes = np.array([r.amplitude for r in responses])
        # A ratio to a failure is noise.
        ratios = amplitudes / (np.nan if first.failure else first.amplitude)
        starts = np.array([r.pulse_index for r in responses]) / s_r_c
        decays = np.array([r.decay_params() for r in responses])

        number = self.acq_data.acq_number
        pulse_data = {
            "acq_number": np.full(len(responses), number),
            "direction": np.full(len(responses), result.direction),
            "pulse": np.arange(1, len(responses) + 1),
            "pulse_start_ms": starts,
            "time_after_first_pulse_ms": starts - starts[0],
            "failure": np.array([r.failure for r in responses]),
            "amplitude_pa": amplitudes,
            "amplitude_ratio": ratios,
            "tail_pa": np.array([r.tail for r in responses]),
            "peak_ms": np.array([r.peak_index for r in responses]) / s_r_c,
            "latency_ms": np.array([r.latency for r in responses]),
            "rise_time_20_80_ms": np.array([r.rise_time for r in responses]),
            "rise_rate_pa/ms": np.array([r.rise_rate for r in responses]),
            "charge_fc": np.array([r.charge for r in responses]),
            "est_tau_ms": np.array([r.est_tau for r in responses]),
            "decay_tau_ms": decays[:, 0],
            "decay_tau_fast_ms": decays[:, 1],
            "decay_tau_slow_ms": decays[:, 2],
            "decay_fraction_fast": decays[:, 3],
            "decay_r2": np.array([r.decay_r2 for r in responses]),
        }
        acq_data = {
            "acq_number": number,
            "direction": result.direction,
            "baseline_pa": result.baseline,
            "noise_sd_pa": result.noise,
            "pulses": len(responses),
            "failures": int(pulse_data["failure"].sum()),
            "amplitude_pa": first.amplitude,
            "paired_pulse_ratio": ratios[1] if len(responses) > 1 else np.nan,
        }
        if output_type == "samples":
            pulse_data = {
                k.removesuffix("_ms") + "_samples" if k.endswith("_ms") else k: (
                    v * s_r_c if k.endswith("_ms") else v
                )
                for k, v in pulse_data.items()
            }
        if format_keys:
            mapper = map_keys([*acq_data, *pulse_data])
            acq_data = {mapper[k]: v for k, v in acq_data.items()}
            pulse_data = {mapper[k]: v for k, v in pulse_data.items()}
        return acq_data, pulse_data
