"""Read-only import of JSON files saved by the old ClampSuite GUI (v0.0.5).

JSON is a legacy format: ClampSuite still opens these files so that old
saved work can be reused, but it no longer writes them (decision log,
2026-12-17). Only the parts that mean the same thing in the old and the new
analysis are imported:

* the raw recording and its metadata, as :class:`AcquisitionData`;
* which acquisitions were rejected;
* for postsynaptic (mini) files, the sample positions of the events that
  were kept after hand curation.

The old per-event measurements and analysis settings are not imported: the
new analysis classes re-measure events with their own, explicitly unit-ed
definitions.

An old experiment folder holds one JSON per acquisition plus
``<experiment>.yaml`` (GUI settings and ``Deleted acqs``) and
``<experiment>.xlsx`` (the old results). Rejected acquisitions are listed
in the YAML (``Deleted acqs: {mini: [343]}``), not in the JSON, so the YAML
files next to the loaded JSON files are read too.
"""

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import yaml

from .acquisition_data import AcquisitionData, build_pulse_segments
from .base_loader import BaseLoader

# Old analyses recorded in voltage clamp; their traces are currents.
_CURRENT_ANALYSES = {"mini", "oepsc"}


@dataclass(frozen=True)
class LegacyCuration:
    """Hand curation saved with a legacy JSON acquisition.

    Attributes:
        analysis: Name of the old analysis that saved the file, e.g.
            ``"mini"`` or ``"current_clamp"``.
        accepted: ``False`` when the acquisition was rejected, either with
            ``accepted: false`` in its JSON or in the ``Deleted acqs`` list
            of the experiment YAML.
        event_positions: Postsynaptic files only (else ``None``). Sample
            positions where the old GUI detected the events that were kept
            (``final_events``), indexing the acquisition from its start.
        event_peaks: Postsynaptic files only (else ``None``). Sample
            positions of the kept events' peaks, in the same order.
        deleted_event_count: Postsynaptic files only (else ``None``).
            Number of events removed by hand; the old GUI saved only the
            count, not their positions.
    """

    analysis: str
    accepted: bool
    event_positions: np.ndarray | None = None
    event_peaks: np.ndarray | None = None
    deleted_event_count: int | None = None


class JSONLoader(BaseLoader):
    """Load legacy ClampSuite JSON files into :class:`AcquisitionData`.

    ``load_files`` returns epochs like the other loaders. The saved curation
    of every loaded acquisition is kept in ``curation``, keyed by acquisition
    number. Rejected acquisitions are still loaded; check
    ``curation[acq_number].accepted``.
    """

    _epoch_map: ClassVar[dict[int, Literal["step", "ramp", "other"]]] = {
        0: "step",
        1: "ramp",
    }

    def __init__(self, callback_func: Callable = print):
        super().__init__(callback_func)
        self.curation: dict[int, LegacyCuration] = {}

    @staticmethod
    def read_json(path: Path | str) -> dict[str, Any]:
        """Read a legacy JSON file as a plain dict (no conversion)."""
        with open(path) as rf:
            return json.load(rf)

    @staticmethod
    def deleted_acqs(directory: Path | str) -> dict[str, set[int]]:
        """Rejected acquisition numbers per old analysis name.

        Collected from the ``Deleted acqs`` section of every YAML file in
        ``directory``; YAML files without that section are ignored.
        """
        deleted: dict[str, set[int]] = defaultdict(set)
        for path in sorted(Path(directory).glob("*.yaml")):
            with open(path) as rf:
                settings = yaml.safe_load(rf)
            if not isinstance(settings, dict):
                continue
            for analysis, numbers in (settings.get("Deleted acqs") or {}).items():
                deleted[analysis].update(int(i) for i in numbers or [])
        return deleted

    def to_acquisition(self, data: dict[str, Any]) -> AcquisitionData:
        """Build :class:`AcquisitionData` from a legacy JSON dict.

        The raw ``array`` is used as saved (gain 1, offset 0); the JSON's
        ``offset`` is the old baseline mean, not a calibration offset. The
        RC window is the old GUI's ``_rc_check_start``/``_rc_check_end``, so
        :attr:`AcquisitionData.acquisition` is the same stretch of samples the
        old analysis used and the saved event positions index it directly.
        """
        array = np.asarray(data["array"], dtype=float)
        fs = float(data["sample_rate"])
        trace_ms = array.size * 1000 / fs
        pulse_start = data["_pulse_start"] * 1000 / fs
        pulse_end = data["_pulse_end"] * 1000 / fs
        ramp = int(data.get("ramp", 0))
        return AcquisitionData(
            acq_number=int(data["acq_number"]),
            array=array,
            epoch=int(data["epoch"]),
            name=str(data["name"]),
            pulse_pattern=int(data["pulse_pattern"]),
            rc_amp=float(data["rc_amp"]),
            rc_check_pulse_start_index=int(data["_rc_check_start"]),
            rc_check_pulse_end_index=int(data["_rc_check_end"]),
            _fs=fs,
            time_stamp=data["time_stamp"],
            pulse_segments=build_pulse_segments(
                amp=float(data["pulse_amp"]),
                delay=pulse_start,
                width=pulse_end - pulse_start,
                num_pulses=1,
                isi=0.0,
                trace_ms=trace_ms,
                ramp=bool(ramp),
            ),
            acq_type=self._epoch_map[ramp],
            units="pA" if data["analysis"] in _CURRENT_ANALYSES else "mV",
        )

    @staticmethod
    def to_curation(data: dict[str, Any], rejected: bool) -> LegacyCuration:
        """Extract the saved hand curation from a legacy JSON dict."""
        accepted = bool(data.get("accepted", True)) and not rejected
        if data["analysis"] != "mini":
            return LegacyCuration(analysis=data["analysis"], accepted=accepted)
        events = data.get("saved_events_dict") or []
        return LegacyCuration(
            analysis="mini",
            accepted=accepted,
            event_positions=np.asarray(data.get("final_events") or [], dtype=int),
            event_peaks=np.asarray([i["_event_peak_x"] for i in events], dtype=int),
            deleted_event_count=int(data.get("deleted_events", 0)),
        )

    def load_files(
        self, file_paths: Sequence[Path | str]
    ) -> defaultdict[int, dict[int, AcquisitionData]]:
        paths = [Path(i) for i in file_paths]
        deleted = {d: self.deleted_acqs(d) for d in {p.parent for p in paths}}
        acquisitions: dict[int, AcquisitionData] = {}
        for count, path in enumerate(paths):
            data = self.read_json(path)
            acq = self.to_acquisition(data)
            rejected = acq.acq_number in deleted[path.parent][data["analysis"]]
            acquisitions[acq.acq_number] = acq
            self.curation[acq.acq_number] = self.to_curation(data, rejected)
            self.callback_func(f"Loaded {count + 1} of {len(paths)}")
        self.set_cycle(acquisitions)
        return self.group_epochs(acquisitions)
