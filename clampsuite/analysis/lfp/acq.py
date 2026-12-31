from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...functions.lfp.evoked import EvokedLFP, LFPResponse
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig, PlotOutput
from ..registry import register_acq_config, register_acquisition
from ..stimulus import stimulus_starts


@register_acq_config
@dataclass(frozen=True)
class LFPAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration for LFP acquisition analysis.

    The response is a small fiber volley followed by a larger field potential, both
    negative. The default search times come from optically evoked responses in slices.
    Low-pass filter noisy traces before the analysis, e.g. at 300 Hz.

    Attributes:
        pulse_starts: Start of every pulse in ms. ``None`` uses the digital output
            pulses of the acquisition (ABF files), or else its command pulses.
        digital_channel: Digital output that triggers the stimulus. Only needed when
            more than one has pulses, e.g. a camera and a light.
        baseline_window: Length of the baseline before the first pulse in ms.
        artifact_window: Time after each pulse start that is ignored, in ms. It must
            end before the fiber volley, which can start less than 1 ms after an
            electrical stimulus. A low-pass filter spreads an artifact in time.
        field_potential_window: Start and end of the field potential search after
            each pulse in ms. The search always stops at the next pulse.
        fiber_volley_window: Earliest start and latest end of the fiber volley
            search after each pulse in ms.
        fiber_volley_gap: The fiber volley search ends this long before the field
            potential, in ms.
        early_field_potential: Field potentials before this time after the pulse, in
            ms, use ``early_fiber_volley_gap`` instead.
        early_fiber_volley_gap: See ``early_field_potential``.
        min_width: Shortest dip or bump, at half height, in ms.
        slope_delay: Start of the field potential after the fiber volley when there
            is no bump between them, in ms.
        field_potential_threshold: A field potential is found when it is larger than
            this many standard deviations of the baseline noise.
        fiber_volley_threshold: The same for the fiber volley.
    """

    pulse_starts: tuple[float, ...] | None = None
    digital_channel: int | None = None
    baseline_window: int | float = 50
    artifact_window: int | float = 0.5
    field_potential_window: tuple[float, float] = (4.4, 20)
    fiber_volley_window: tuple[float, float] = (0.9, 49)
    fiber_volley_gap: int | float = 4
    early_field_potential: int | float = 7.4
    early_fiber_volley_gap: int | float = 2
    min_width: int | float = 0.5
    slope_delay: int | float = 1
    field_potential_threshold: int | float = 4
    fiber_volley_threshold: int | float = 3

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"


@register_acquisition
@dataclass
class LFPAcquisition(BaseAcquisitionAnalysis):
    """LFP acquisition analysis class.

    Measures the field response to every pulse, see
    :class:`~clampsuite.functions.lfp.evoked.EvokedLFP`.
    """

    def __post_init__(self):
        self._result: EvokedLFP | None = None

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"

    def analyze(self, config: LFPAcquisitionConfig | None = None) -> None:
        """Measure the field response to every pulse.

        Args:
            config: Analysis parameters; ``None`` uses the defaults.

        Raises:
            ValueError: If there are no pulses, if they are outside the trace, or if
                a search window ends before it starts. A response that is not found
                is not an error.
        """
        if config is None:
            config = LFPAcquisitionConfig()
        # Read first: it updates the sampling rate when a preprocessor resamples.
        trace = self.acq_data.acquisition
        try:
            result = EvokedLFP(
                data=trace,
                sample_rate=self.acq_data.fs,
                pulse_starts=stimulus_starts(
                    self.acq_data, config.pulse_starts, config.digital_channel
                ),
                baseline_window=config.baseline_window,
                artifact_window=config.artifact_window,
                field_potential_window=config.field_potential_window,
                fiber_volley_window=config.fiber_volley_window,
                fiber_volley_gap=config.fiber_volley_gap,
                early_field_potential=config.early_field_potential,
                early_fiber_volley_gap=config.early_fiber_volley_gap,
                min_width=config.min_width,
                slope_delay=config.slope_delay,
                field_potential_threshold=config.field_potential_threshold,
                fiber_volley_threshold=config.fiber_volley_threshold,
            )
            result.analyze()
        except ValueError as err:
            raise ValueError(f"Acquisition {self.acq_data.acq_number}: {err}") from err
        self._analysis_done()
        self._result = result

    def _analyzed(self) -> EvokedLFP:
        if self._result is None:
            raise ValueError("No results. Run analysis first.")
        return self._result

    def responses(self) -> list[LFPResponse]:
        """The response to every pulse, in the order of the pulses."""
        return list(self._analyzed().responses)

    def _points(self, name: Literal["fv_index", "fp_index", "slope_start"]):
        result = self._analyzed()
        found = [getattr(r, name) for r in result.responses if getattr(r, name) >= 0]
        index = np.array(found, dtype=int)
        return index / result.s_r_c, result.data[index]

    def fiber_volleys(self) -> PlotOutput:
        """Time (ms) and value of every fiber volley that was found.

        A volley measured as the mean of its window has that mean as its value.
        """
        result = self._analyzed()
        x, _ = self._points("fv_index")
        heights = [r.fv_amplitude for r in result.responses if r.fv_index >= 0]
        return x, np.array(heights) + result.baseline

    def field_potentials(self) -> PlotOutput:
        """Time (ms) and value of every field potential that was found."""
        return self._points("fp_index")

    def slope_starts(self) -> PlotOutput:
        """Time (ms) and value where every field potential starts."""
        return self._points("slope_start")

    def slope_fits(self) -> list[PlotOutput]:
        """Time (ms) and value of every slope fit."""
        result = self._analyzed()
        lines = [result.slope_line(r) for r in result.responses if r.fit_start >= 0]
        return [(x / result.s_r_c, y) for x, y in lines]

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        """Measurements of the acquisition and of every pulse.

        Amplitudes and slopes are negative, like the responses. What was not found is
        NaN. ``slope_per_fiber_volley`` is the slope divided by the fiber volley
        amplitude (1/ms). ``fiber_volley_is_mean`` marks volleys without a dip of
        their own, whose amplitude is the mean of the search window and whose time is
        its middle.

        Args:
            output_type: Unit of the times. ``"samples"`` also changes ``_ms`` in
                their names to ``_samples``; slopes keep their unit.
            format_keys: Return the column names of the tables.

        Returns:
            tuple[dict, dict]: One value per key for the acquisition, and one array
            per key, with a value per pulse, for the pulses.
        """
        result = self._analyzed()
        responses = result.responses
        pulses = np.array([r.pulse_index for r in responses])
        fv_index = np.array([r.fv_index for r in responses])
        fp_index = np.array([r.fp_index for r in responses])
        fv_found, fp_found = fv_index >= 0, fp_index >= 0
        amplitudes = np.array([r.fp_amplitude for r in responses])
        slopes = np.array([r.slope for r in responses])
        starts = pulses / result.s_r_c

        number = self.acq_data.acq_number
        pulse_data = {
            "acq_number": np.full(len(responses), number),
            "pulse": np.arange(1, len(responses) + 1),
            "pulse_start_ms": starts,
            "time_after_first_pulse_ms": starts - starts[0],
            "fiber_volley_found": fv_found,
            "fiber_volley_is_mean": np.array([r.fv_is_mean for r in responses]),
            "fiber_volley_mv": np.array([r.fv_amplitude for r in responses]),
            "fiber_volley_peak_ms": np.where(fv_found, fv_index, np.nan) / result.s_r_c,
            "fiber_volley_time_to_peak_ms": (
                np.where(fv_found, fv_index - pulses, np.nan) / result.s_r_c
            ),
            "field_potential_found": fp_found,
            "field_potential_mv": amplitudes,
            "field_potential_ratio": amplitudes / amplitudes[0],
            "field_potential_peak_ms": (
                np.where(fp_found, fp_index, np.nan) / result.s_r_c
            ),
            "field_potential_time_to_peak_ms": (
                np.where(fp_found, fp_index - pulses, np.nan) / result.s_r_c
            ),
            "slope_mv/ms": slopes,
            "slope_ratio": slopes / slopes[0],
            "slope_per_fiber_volley": np.array([r.slope_ratio for r in responses]),
        }
        several = len(responses) > 1
        acq_data = {
            "acq_number": number,
            "baseline_mv": result.baseline,
            "noise_sd_mv": result.noise,
            "pulses": len(responses),
            "field_potentials_found": int(fp_found.sum()),
            "fiber_volleys_found": int(fv_found.sum()),
            "fiber_volley_mv": responses[0].fv_amplitude,
            "field_potential_mv": amplitudes[0],
            "slope_mv/ms": slopes[0],
            "paired_pulse_ratio": (
                pulse_data["field_potential_ratio"][1] if several else np.nan
            ),
            "slope_paired_pulse_ratio": (
                pulse_data["slope_ratio"][1] if several else np.nan
            ),
        }
        if output_type == "samples":
            pulse_data = {
                k.removesuffix("_ms") + "_samples" if k.endswith("_ms") else k: (
                    v * result.s_r_c if k.endswith("_ms") else v
                )
                for k, v in pulse_data.items()
            }
        if format_keys:
            mapper = map_keys([*acq_data, *pulse_data])
            acq_data = {mapper[k]: v for k, v in acq_data.items()}
            pulse_data = {mapper[k]: v for k, v in pulse_data.items()}
        return acq_data, pulse_data
