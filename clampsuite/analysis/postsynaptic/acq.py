import warnings
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ...functions.mspsc import (
    BaselineMethods,
    EventMethods,
    PostsynapticEvent,
    create_events,
    deconvolve_array,
    find_events,
    template_match,
)
from ...functions.template_psc import TemplateParams
from ...functions.utilities import map_keys
from ...preprocess.filter import FIRFilter
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class PostSynapticAcquisitionConfig(BaseAcquisitionConfig):
    """Per-acquisition PSC detection parameters.

    ``invert`` selects the event direction: ``False`` for inward (negative-going)
    currents, ``True`` for outward (positive-going) ones. The analysis derives the
    template's sign from it, so only ``|template_params.amplitude|`` matters.

    ``baseline_method`` picks the event-baseline finder: ``"climb"`` (default;
    walks back up the rise to the pre-event top and returns the knee where the
    drop begins; independent of the holding current) or ``"slope_walk"`` (the
    original algorithm; its result depends on the holding current).

    ``decay_rise`` rejects events whose estimated decay is not longer than their
    rise. Turn it on for cells with slow events and membrane noise (pyramidal
    neurons, MSNs); leave it off for cells with very fast events (PV neurons),
    where it rejects real ones.
    """

    @staticmethod
    def analysis_key() -> str:
        return "psc"

    template_params: TemplateParams = field(default_factory=TemplateParams)
    sensitivity: int | float = 4
    amp_threshold: int | float = 4
    mini_spacing: int | float = 2
    min_rise_time: int | float = 0.3
    max_rise_time: int | float = 4
    min_decay_time: int | float = 0.5
    event_length: int | float = 30
    decay_rise: bool = False
    invert: bool = False
    method: EventMethods = "weiner"
    curve_fit_decay: Literal[0, 1, 2] = 0
    baseline_method: BaselineMethods = "climb"


@register_acquisition
@dataclass
class PostSynapticAcquisition(BaseAcquisitionAnalysis):
    @staticmethod
    def analysis_key():
        return "psc"

    def __post_init__(self):
        events: list[PostsynapticEvent] = []
        self._events = events
        self._decon_filter = FIRFilter(
            order=351,
            high_pass=None,
            high_width=0,
            low_pass=300,
            low_width=100,
            window="hann",
        )
        self._config = None

    def analyze(
        self,
        config: PostSynapticAcquisitionConfig | None,
        event_positions: ArrayLike | None = None,
    ) -> None:
        """Detect and measure events, or measure events at given positions.

        Args:
            config: Analysis parameters; ``None`` uses the defaults.
            event_positions: Sample indices where the event windows start, e.g.
                hand-curated events (``LegacyCuration.event_positions``). They
                index the acquisition before preprocessing and are scaled when a
                ``Resample`` preprocessor changes the sampling rate. Detection
                and screening are skipped, so an event is kept whatever its
                amplitude, rise, decay or spacing. ``None`` detects events; an
                empty sequence means the acquisition has no events.

        Peaks are searched for again from each position, so they follow the
        current preprocessing. On an unfiltered trace the search can stop at
        noise or at a neighboring event: low-pass filter as for detection.

        A position is dropped with a ``UserWarning`` when its window runs past
        the end of the trace, when no peak is found, or when it leads to the
        same peak as an earlier position. Positions outside the trace raise a
        ``ValueError``.
        """
        if config is None:
            config = PostSynapticAcquisitionConfig()

        acquisition = self.acq_data.acquisition
        if event_positions is None:
            events = self._detect_events(acquisition, config)
        else:
            events = self._events_at(acquisition, config, event_positions)

        end_index = len(events) - 1
        for index, event in enumerate(events):
            if index < end_index and index > 0:
                event.curve_fit_decay(
                    config.curve_fit_decay,
                    events[index + 1]["baseline_index"],
                )
            else:
                event.curve_fit_decay(config.curve_fit_decay, None)
        self._config = config
        self._events = events

    def _detect_events(
        self, acquisition: np.ndarray, config: PostSynapticAcquisitionConfig
    ) -> list[PostsynapticEvent]:
        """Detect events, measure them and keep those that pass screening."""
        template_params = self._signed_template(config)

        if config.method == "template_match":
            output = template_match(acquisition, template_params)
        else:
            output = deconvolve_array(
                acquisition,
                self.acq_data.fs,
                template_params,
                config.method,
                self._decon_filter,
            )

        starts = find_events(
            output, config.mini_spacing, config.sensitivity, self.acq_data.fs
        )
        candidates, _ = self._measure_events(acquisition, config, starts)

        criteria = create_events.EventCriteria(
            config.mini_spacing,
            config.amp_threshold,
            config.min_rise_time,
            config.max_rise_time,
            config.min_decay_time,
            config.decay_rise,
        )
        # Spacing is measured from the last *accepted* event, so a rejected
        # candidate cannot suppress its neighbor.
        events: list[PostsynapticEvent] = []
        for event in candidates:
            previous = events[-1] if events else None
            if create_events.check_event(event, previous, criteria):
                events.append(event)
        return events

    def _events_at(
        self,
        acquisition: np.ndarray,
        config: PostSynapticAcquisitionConfig,
        event_positions: ArrayLike,
    ) -> list[PostsynapticEvent]:
        """Measure the events at given positions, without screening."""
        positions = np.asarray(event_positions)
        if positions.size == 0:
            return []
        if positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer):
            raise ValueError("event_positions must be a 1-D sequence of sample indices")
        positions = np.sort(positions)
        # `acquisition` was read before this, so the multiplier is up to date.
        scaled = positions * self.acq_data._fs_multiplier
        outside = (positions < 0) | (scaled >= acquisition.size)
        if outside.any():
            raise ValueError(
                f"Acquisition {self.acq_data.acq_number}: event positions "
                f"{positions[outside].tolist()} are outside the trace"
            )

        starts = np.round(scaled).astype(int)
        events, dropped = self._measure_events(acquisition, config, starts)
        for reason, indices in dropped.items():
            warnings.warn(
                f"Acquisition {self.acq_data.acq_number}: dropped event positions "
                f"{positions[indices].tolist()} ({reason})",
                UserWarning,
                stacklevel=3,
            )
        # A stacked event can peak before the one that starts ahead of it.
        return sorted(events, key=lambda event: event["peak_index"])

    def _measure_events(
        self,
        acquisition: np.ndarray,
        config: PostSynapticAcquisitionConfig,
        starts: np.ndarray,
    ) -> tuple[list[PostsynapticEvent], dict[str, list[int]]]:
        """Measure one event per start index.

        Returns:
            The measured events, and the indices into ``starts`` that gave no
            event, grouped by reason.
        """
        window = config.event_length * self.acq_data.s_r_c
        peaks: set[float] = set()
        events: list[PostsynapticEvent] = []
        dropped: defaultdict[str, list[int]] = defaultdict(list)
        for index, start in enumerate(starts):
            if (acquisition.size - start) < window:
                dropped["too close to the end of the trace"].append(index)
                continue
            event = PostsynapticEvent(
                array=acquisition,
                fs=self.acq_data.fs,
                start_index=start,
                event_length=config.event_length,
                invert=config.invert,
                baseline_method=config.baseline_method,
            )
            event.find_peak()
            peak = event["peak_index"]
            if peak <= 0:
                dropped["no peak found"].append(index)
            elif peak in peaks:
                dropped["same peak as an earlier position"].append(index)
            else:
                peaks.add(peak)
                event.find_baseline()
                event.estimate_decay()
                events.append(event)
        return events, dropped

    @staticmethod
    def _signed_template(config: PostSynapticAcquisitionConfig) -> TemplateParams:
        """Template whose sign matches the event direction set by ``invert``.

        A template of the wrong sign makes deconvolution/correlation peaks
        negative, leaving detection to side-lobes (deconvolution) or nothing at
        all (template matching).
        """
        amplitude = abs(config.template_params.amplitude)
        sign = 1 if config.invert else -1
        return replace(config.template_params, amplitude=sign * amplitude)

    def events(self) -> tuple[np.ndarray, np.ndarray]:
        y = []
        x = []
        for event in self._events:
            x_, y_ = event.event()
            y.append(y_)
            x.append(x_)
        return np.array(x), np.array(y)

    def peaks(self) -> tuple[np.ndarray, np.ndarray]:
        e_loc = [i.peak() for i in self._events]
        return np.array([i[0] for i in e_loc]), np.array([i[1] for i in e_loc])

    def baselines(self) -> tuple[np.ndarray, np.ndarray]:
        e_loc = [i.baseline() for i in self._events]
        return np.array([i[0] for i in e_loc]), np.array([i[1] for i in e_loc])

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ):
        if self._config is None:
            raise ValueError("No config detected. Run analysis first.")
        acq_data = {}
        # Seconds, so the event frequency is a plain count / length.
        acq_time = len(self.acq_data.acquisition) / self.acq_data.fs
        acq_data["acq_length_s"] = acq_time
        acq_data["acq_number"] = self.acq_data.acq_number
        event_data = defaultdict(list)

        if len(self._events) < 1:
            acq_data["freq_hz"] = 0.0
            if format_keys:
                key_mapper = map_keys(acq_data.keys())
                acq_data = {key_mapper[k]: v for k, v in acq_data.items()}
                key_mapper = map_keys(event_data.keys())
                event_data = {key_mapper[k]: v for k, v in event_data.items()}
            return acq_data, event_data

        for event in self._events:
            sdata = event.data(output_type=output_type)
            for key, value in sdata.items():
                event_data[key].append(value)
        event_data = {key: np.array(value) for key, value in event_data.items()}
        event_data["acq_number"] = np.array(
            [self.acq_data.acq_number] * len(self._events)
        )
        acq_data["freq_hz"] = len(self._events) / (acq_time)

        iei = np.diff(event_data["peak_ms"])
        acq_data["iei_ms"], acq_data["exp(log(iei_ms))"] = _mean_and_log_mean(iei)
        for i in ["est_tau_ms", "rise_time_ms", "amplitude_pa", "rise_rate_pa/ms"]:
            temp = event_data[i][(event_data[i] > 0) & ~np.isnan(event_data[i])]
            acq_data[i], acq_data[f"{i}_log"] = _mean_and_log_mean(temp)

        if format_keys:
            key_mapper = map_keys(acq_data.keys())
            acq_data = {key_mapper[k]: v for k, v in acq_data.items()}
            key_mapper = map_keys(event_data.keys())
            event_data = {key_mapper[k]: v for k, v in event_data.items()}
        return acq_data, event_data


def _mean_and_log_mean(values: np.ndarray) -> tuple[float, float]:
    """Arithmetic and geometric mean; NaN (without warnings) when empty."""
    if values.size == 0:
        return np.nan, np.nan
    return float(np.mean(values)), float(np.exp(np.mean(np.log(values))))
