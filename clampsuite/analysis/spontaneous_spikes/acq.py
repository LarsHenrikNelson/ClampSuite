from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from ...functions.current_clamp import (
    adaptation_index,
    coefficient_of_variation,
    divisor_sfa,
    local_sfa,
)
from ...functions.spontaneous_spikes import (
    ANALYSIS_VARIABLES,
    find_spikes,
    presence,
    waveform_features,
)
from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig, PlotOutput
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class SpontaneousSpikeAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration for spontaneous (loose-patch) spike detection.

    Attributes:
        threshold: Detection threshold in median absolute deviations (MAD) below
            the median of the trace.
        prominence: Multiple of the detection threshold (``threshold * MAD``) that
            a spike's peak-to-peak amplitude must exceed.
        start: Start of the spike waveform window, in ms before the trough.
        end: End of the spike waveform window, in ms after the trough.
        min_width: Minimum trough width in ms, measured at half its prominence.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "spontaneous_spikes"

    threshold: float = 7.0
    prominence: float = 2.0
    start: float = 2.0
    end: float = 3.0
    min_width: float = 0.5


@register_acquisition
@dataclass
class SpontaneousSpikeAcquisition(BaseAcquisitionAnalysis):
    """Spontaneous spiking acquisition analysis class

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
        return "spontaneous_spikes"

    def __post_init__(self):
        self._config: SpontaneousSpikeAcquisitionConfig | None = None
        self._analysis_variables = {
            "spike_index": np.ndarray(0),
            "waveforms": np.ndarray(0),
        }

    def analyze(self, config: SpontaneousSpikeAcquisitionConfig | None) -> None:
        """Finds the spikes and measures their waveforms.

        Args:
            config: Analysis configuration. ``None`` uses the
                ``SpontaneousSpikeAcquisitionConfig`` defaults.
        """
        if config is None:
            config = SpontaneousSpikeAcquisitionConfig()
        self._config = config
        acquisition = self.acq_data.acquisition
        spikes, waveforms = find_spikes(acquisition, self.acq_data.fs, **asdict(config))
        self._analysis_variables = {"spike_index": spikes, "waveforms": waveforms}
        if len(spikes) > 0:
            features = waveform_features(waveforms)
            self._analysis_variables.update(asdict(features))

    def waveforms(self) -> PlotOutput:
        """Spike waveforms for plotting.

        Returns:
            PlotOutput: Time axis in ms from the window start, and the waveforms
            (one row per spike; empty when no spike was found).
        """
        waveforms = self._analysis_variables["waveforms"]
        length = waveforms.shape[1] if waveforms.ndim == 2 else 0
        return np.arange(length) / self.acq_data.s_r_c, waveforms

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        """Acquisition summary and per-spike measurements.

        Args:
            output_type: Unit of times and intervals, ``"ms"`` or ``"samples"``.
                Keys ending in ``_index`` are renamed to the unit
                (``spike_index`` -> ``spike_ms``).
            format_keys: Whether to format the keys for display (``map_keys``).

        Returns:
            tuple[dict, dict]: Acquisition summary, and per-spike arrays (spike
            time, waveform features, ``acq_number``). The waveforms are not
            included; use ``waveforms()``.

        Raises:
            ValueError: If the acquisition has not been analyzed.
        """
        if self._config is None:
            raise ValueError("No config detected. Run analysis first.")
        rec_length_s = self.acq_data.acquisition.size / self.acq_data.fs
        scale = self.acq_data.s_r_c if output_type == "ms" else 1.0
        spike_index = self._analysis_variables["spike_index"]
        spike_times = spike_index / scale
        iei = np.diff(spike_times)
        acq_data = {
            "acq_number": self.acq_data.acq_number,
            "frequency_hz": spike_index.size / rec_length_s,
            "n_spikes": spike_index.size,
            f"iei_{output_type}": iei.mean() if len(iei) > 0 else np.nan,
            f"exp(log(iei_{output_type}))": (
                np.exp(np.mean(np.log(iei))) if len(iei) > 0 else np.nan
            ),
            "cv": coefficient_of_variation(spike_times),
            "adaptation_index": adaptation_index(spike_times),
            "divisor_sfa": divisor_sfa(spike_times),
            "local_sfa": local_sfa(spike_times),
        }
        acq_data.update(
            asdict(
                presence(spike_times, 0, self.acq_data.acquisition.size / scale),
            )
        )
        for i in ANALYSIS_VARIABLES:
            if i in self._analysis_variables:
                if "index" in i:
                    key = i.replace("index", output_type)
                    acq_data[key] = self._analysis_variables[i].mean() / scale
                else:
                    acq_data[i] = self._analysis_variables[i].mean()

        spk_data = {}
        for key, value in self._analysis_variables.items():
            if key == "waveforms":
                continue
            if "index" in key:
                spk_data[key.replace("index", output_type)] = value / scale
            else:
                spk_data[key] = value
        spk_data["acq_number"] = np.full(spike_index.size, self.acq_data.acq_number)

        if format_keys:
            key_mapper = map_keys(acq_data.keys())
            acq_data = {key_mapper[k]: v for k, v in acq_data.items()}
            key_mapper = map_keys(spk_data.keys())
            spk_data = {key_mapper[k]: v for k, v in spk_data.items()}

        return acq_data, spk_data
