from dataclasses import asdict, dataclass
from operator import index as as_index
from typing import Literal

import numpy as np

from ...functions.current_clamp import (
    coefficient_of_variation,
    divisor_sfa,
    local_sfa,
)
from ...functions.spontaneous_spikes import (
    ANALYSIS_VARIABLES,
    extract_waveforms,
    find_spikes,
    has_full_window,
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
        self._event_ids: list[int] = []
        self._next_event_id = 0
        self._trace: np.ndarray | None = None

    def analyze(self, config: SpontaneousSpikeAcquisitionConfig | None) -> None:
        """Finds the spikes and measures their waveforms.

        Args:
            config: Analysis configuration. ``None`` uses the
                ``SpontaneousSpikeAcquisitionConfig`` defaults.

        Analyzing again discards hand edits (:meth:`add_spike`,
        :meth:`remove_spike`) with a ``UserWarning``.
        """
        if config is None:
            config = SpontaneousSpikeAcquisitionConfig()
        acquisition = self.acq_data.acquisition
        spikes, waveforms = find_spikes(acquisition, self.acq_data.fs, **asdict(config))
        self._analysis_done()
        self._config = config
        self._trace = acquisition
        self._event_ids = list(range(len(spikes)))
        self._next_event_id = len(spikes)
        self._store_spikes(spikes, waveforms)

    def _store_spikes(self, spikes: np.ndarray, waveforms: np.ndarray) -> None:
        self._analysis_variables = {"spike_index": spikes, "waveforms": waveforms}
        if len(spikes) > 0:
            features = waveform_features(waveforms)
            self._analysis_variables.update(asdict(features))

    def event_ids(self) -> list[int]:
        """Id of every spike, in the order of ``waveforms()`` and the spike table
        of ``data()``.

        A spike keeps its id until the acquisition is analyzed again, and ids of
        removed spikes are not reused.
        """
        return list(self._event_ids)

    def add_spike(self, index: int, search_ms: float = 1.0) -> int:
        """Add a spike by hand, without threshold screening.

        Args:
            index: Sample index of the preprocessed trace near the spike's trough.
                The spike is placed at the lowest point within ``search_ms``.
            search_ms: How far to look for the trough on either side, in ms.

        Returns:
            int: Id of the new spike.

        Raises:
            ValueError: If there is no trough within reach, if the spike is too
                close to the edge of the trace for a full waveform, or if it is
                already in the list. Nothing is changed.
        """
        config, trace = self._editable()
        index = as_index(index)
        if not 0 <= index < trace.size:
            raise ValueError(f"Spike position {index} is outside the trace")
        reach = int(search_ms * self.acq_data.s_r_c)
        first = max(index - reach, 0)
        window = trace[first : index + reach + 1]
        lowest = int(np.argmin(window))
        # The lowest point at an edge means the trace is still falling there.
        if lowest in (0, window.size - 1):
            raise ValueError(f"No trough within {search_ms} ms of {index}")
        trough = first + lowest
        spikes = self._analysis_variables["spike_index"].astype(int)
        if trough in spikes:
            raise ValueError(f"The spike at {trough} is already in the list")
        if not has_full_window(
            np.array([trough]),
            trace.size,
            self.acq_data.fs,
            config.start,
            config.end,
        ).all():
            raise ValueError(
                f"The spike at {trough} is too close to the edge of the trace for a "
                f"full waveform ({config.start} ms before, {config.end} ms after)"
            )

        event_id = self._next_event_id
        self._next_event_id += 1
        position = int(np.searchsorted(spikes, trough))
        self._event_ids.insert(position, event_id)
        self._store_edit(np.insert(spikes, position, trough))
        return event_id

    def remove_spike(self, event_id: int) -> None:
        """Remove a spike by hand."""
        self._editable()
        if event_id not in self._event_ids:
            raise ValueError(
                f"Acquisition {self.acq_data.acq_number} has no spike {event_id}"
            )
        position = self._event_ids.index(event_id)
        del self._event_ids[position]
        self._store_edit(np.delete(self._analysis_variables["spike_index"], position))

    def _editable(self) -> tuple[SpontaneousSpikeAcquisitionConfig, np.ndarray]:
        """Config and trace of the last analysis, if edits can still use them."""
        if self._config is None or self._trace is None:
            raise ValueError("No spikes to edit. Run analysis first.")
        self._check_trace_unchanged(self._trace)
        return self._config, self._trace

    def _store_edit(self, spikes: np.ndarray) -> None:
        config, trace = self._editable()
        waveforms = extract_waveforms(
            trace, spikes, self.acq_data.fs, config.start, config.end
        )
        self._store_spikes(spikes, waveforms)
        self._edit_done()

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
