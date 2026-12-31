import threading
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.base import BaseAcquisitionConfig, BaseConfig, BaseEpochAnalysis
from ..analysis.postsynaptic.epoch import PostSynapticEpoch
from ..analysis.registry import AnalysisRegistry
from ..loader import ABFLoader, AcquisitionData, JSONLoader, ScanImageLoader
from ..loader.base_loader import BaseLoader
from ..preprocess.base import Preprocessor


class ExpManager:
    """Orchestrates loading, preprocessing and analysis of acquisitions.

    Acquisitions are loaded with :meth:`load_acqs` (the loader is
    auto-detected from the first file suffix), preprocessed with
    :meth:`add_preprocessor` and analyzed with :meth:`analyze` for every
    registered analysis config added via :meth:`add_analyses`.
    :meth:`get_all_data` collects the per-analysis feature tables.
    :meth:`reject` and :meth:`restore` leave acquisitions out of the tables, and
    :meth:`analyze_epoch` and :meth:`analyze_acquisition` repeat a part of the
    analysis with other settings.
    """

    def __init__(self):
        self.callback_func: Callable = print
        self._cancelled = threading.Event()
        self.clear()

    def clear(self) -> None:
        """Remove all data, results and settings; only the callback is kept."""
        self.analysis_config: list[BaseConfig] = []
        self.analysis: dict[str, dict[int, BaseEpochAnalysis]] = {}
        self.preprocessing_params: list[Preprocessor] = []
        self.epochs: dict[int, dict[int, AcquisitionData]] = {}
        self.loader: BaseLoader | None = None
        self.event_positions: dict[int, np.ndarray] = {}
        self.rejected: set[int] = set()

    def set_callback(self, callback_func: Callable) -> None:
        self.callback_func = callback_func

    def load_acqs(
        self,
        file_path: list[Path] | str | Path,
    ) -> None:
        """Load acquisitions and group them into epochs.

        The loader is auto-detected from the suffix of the first path and
        reused for subsequent calls.
        """
        if isinstance(file_path, (str, Path)):
            paths: list[Path] = [Path(file_path)]
        else:
            paths = [Path(i) for i in file_path]
        if self.loader is None:
            if paths[0].suffix == ".mat":
                self.loader = ScanImageLoader(self.callback_func)
            elif paths[0].suffix == ".json":
                self.loader = JSONLoader(self.callback_func)
            elif paths[0].suffix == ".abf":
                self.loader = ABFLoader(self.callback_func)
            else:
                raise ValueError("File type not supported")
        self.epochs.update(self.loader.load_files(paths))
        self.callback_func("Loaded acquisitions")

    def apply_curation(self) -> None:
        """Use the hand curation saved in the loaded legacy JSON files.

        The next :meth:`analyze` skips rejected acquisitions in every analysis,
        and the postsynaptic analysis measures the kept events instead of
        detecting events. Call it after :meth:`load_acqs`, and again after
        loading more files. The rejected acquisitions stay loaded.
        """
        if not isinstance(self.loader, JSONLoader):
            raise ValueError("Only legacy JSON files carry saved curation")
        curation = self.loader.curation
        self.rejected = {k for k, v in curation.items() if not v.accepted}
        self.event_positions = {
            k: v.event_positions
            for k, v in curation.items()
            if v.event_positions is not None
        }

    def add_analyses(self, param_type: list[BaseConfig]) -> None:
        """Add epoch analysis config instances to be run by ``analyze``."""
        self.analysis_config.extend(param_type)

    def add_preprocessor(self, preprocessor: Preprocessor | list[Preprocessor]) -> None:
        """Add a preprocessor (or list of preprocessors) to every loaded
        acquisition. The preprocessors are recorded in
        ``preprocessing_params``.
        """
        for epoch in self.epochs.values():
            for acq in epoch.values():
                acq.add_preprocessor(preprocessor)
        if isinstance(preprocessor, Preprocessor):
            self.preprocessing_params.append(preprocessor)
        else:
            self.preprocessing_params.extend(preprocessor)

    def get_acquisition(self, acq_number: int) -> AcquisitionData:
        """The loaded acquisition with this number."""
        return self.epochs[self._epoch_of(acq_number)][acq_number]

    def _epoch_of(self, acq_number: int) -> int:
        for epoch_id, acqs in self.epochs.items():
            if acq_number in acqs:
                return epoch_id
        raise ValueError(f"Acquisition {acq_number} is not loaded")

    def analyze(self) -> bool:
        """Run every configured analysis on all loaded epochs.

        For each analysis config, one epoch analyzer per epoch is created
        from the registry, filled with the epoch's acquisitions and
        analyzed. Results are stored under the analysis string key as
        ``{analysis_key: {epoch_id: epoch analysis}}``.

        Acquisitions in ``rejected`` are skipped, and so are those an analysis
        does not accept (current ramps in ``"current_clamp"``, everything else in
        ``"ramp"``). An epoch with no other acquisitions gets no analyzer. Postsynaptic epochs measure the events
        in ``event_positions`` instead of detecting them. Both are filled by
        :meth:`apply_curation`.

        The callback gets a message after every acquisition. Results are
        replaced only when everything is analyzed: after :meth:`cancel` or an
        error the previous results stay. Hand edits in replaced results are
        discarded with a ``UserWarning``.

        Returns:
            bool: ``False`` if the analysis was cancelled.
        """
        return self._run(
            [(cfg, i) for cfg in self.analysis_config for i in self.epochs]
        )

    def analyze_epoch(
        self, analysis_key: str, epoch_id: int, config: BaseConfig | None = None
    ) -> bool:
        """Analyze one epoch again, like :meth:`analyze`.

        Args:
            analysis_key: Analysis to run, e.g. ``"psc"``.
            epoch_id: Epoch to analyze.
            config: New settings for this epoch. ``None`` uses its last settings.

        Returns:
            bool: ``False`` if the analysis was cancelled.
        """
        if epoch_id not in self.epochs:
            raise ValueError(f"Epoch {epoch_id} is not loaded")
        if config is None:
            config = self._last_config(analysis_key, epoch_id)
        elif config.analysis_key() != analysis_key:
            raise ValueError(
                f"The config is for {config.analysis_key()!r}, not {analysis_key!r}"
            )
        return self._run([(config, epoch_id)])

    def analyze_acquisition(
        self,
        analysis_key: str,
        acq_number: int,
        config: BaseAcquisitionConfig | None = None,
    ) -> None:
        """Analyze one acquisition again and keep the rest of its epoch.

        Hand edits of this acquisition are discarded with a ``UserWarning``.

        Args:
            analysis_key: Analysis to run, e.g. ``"psc"``.
            acq_number: Acquisition to analyze.
            config: New settings for this acquisition, used until it is analyzed
                again. ``None`` uses the settings of its epoch.
        """
        epoch_id = self._epoch_of(acq_number)
        analyzer = self.analysis.get(analysis_key, {}).get(epoch_id)
        epoch_class = AnalysisRegistry.get_epoch(analysis_key)
        if not epoch_class.accepts(self.epochs[epoch_id][acq_number]):
            raise ValueError(
                f"Acquisition {acq_number} cannot be analyzed by {analysis_key!r}"
            )
        if analyzer is None or acq_number not in analyzer._acquisitions:
            raise ValueError(
                f"Acquisition {acq_number} has no {analysis_key!r} analysis yet"
            )
        if config is not None and config.analysis_key() != analysis_key:
            raise ValueError(
                f"The config is for {config.analysis_key()!r}, not {analysis_key!r}"
            )
        self._analyze_one(analyzer, acq_number, config)

    def cancel(self) -> None:
        """Stop a running :meth:`analyze` or :meth:`analyze_epoch` after the current
        acquisition. Can be called from the callback or from another thread.
        """
        self._cancelled.set()

    def reject(self, acq_number: int) -> None:
        """Leave an acquisition out of the tables of every analysis.

        Nothing is deleted: :meth:`restore` brings it back with its results.
        """
        self._epoch_of(acq_number)
        self.rejected.add(acq_number)
        self._share_rejected()

    def restore(self, acq_number: int) -> None:
        """Undo :meth:`reject`.

        Analyses that ran while the acquisition was rejected skipped it, so it is
        analyzed now with the last settings of its epoch.
        """
        epoch_id = self._epoch_of(acq_number)
        if acq_number not in self.rejected:
            return
        acqs = self.epochs[epoch_id]
        for analysis_key, analyzed_epochs in self.analysis.items():
            epoch_class = AnalysisRegistry.get_epoch(analysis_key)
            if not epoch_class.accepts(acqs[acq_number]):
                continue
            analyzer = analyzed_epochs.get(epoch_id)
            if analyzer is not None and acq_number in analyzer._acquisitions:
                continue
            config = self._last_config(analysis_key, epoch_id)
            added = epoch_class(config)
            added.load_acquisitions(epoch_id, {acq_number: acqs[acq_number]})
            self._analyze_one(added, acq_number)
            if analyzer is None:
                epochs = {**analyzed_epochs, epoch_id: added}
                self.analysis[analysis_key] = {
                    i: epochs[i] for i in self.epochs if i in epochs
                }
            else:
                # Keep the loading order, which is the row order of the tables.
                merged = {**analyzer._acquisitions, **added._acquisitions}
                analyzer._acquisitions = {i: merged[i] for i in acqs if i in merged}
        self.rejected.discard(acq_number)
        self._share_rejected()

    def _share_rejected(self) -> None:
        for analyzed_epochs in self.analysis.values():
            for analyzer in analyzed_epochs.values():
                analyzer.rejected = {
                    i for i in analyzer._acquisitions if i in self.rejected
                }

    def _last_config(self, analysis_key: str, epoch_id: int) -> BaseConfig:
        """Settings an epoch was analyzed with, or else those of the analysis."""
        analyzer = self.analysis.get(analysis_key, {}).get(epoch_id)
        if analyzer is not None:
            return analyzer.config
        for config in reversed(self.analysis_config):
            if config.analysis_key() == analysis_key:
                return config
        raise ValueError(f"No config for analysis {analysis_key!r}")

    def _analyze_one(
        self,
        analyzer: BaseEpochAnalysis,
        acq_number: int,
        config: BaseAcquisitionConfig | None = None,
    ) -> None:
        if isinstance(analyzer, PostSynapticEpoch):
            positions = self.event_positions.get(acq_number)
            analyzer.analyze_acquisition(acq_number, config, event_positions=positions)
        else:
            analyzer.analyze_acquisition(acq_number, config)

    def _run(self, jobs: list[tuple[BaseConfig, int]]) -> bool:
        """Analyze (config, epoch id) pairs, then store all results at once."""
        self._cancelled.clear()
        analyzers: list[tuple[str, int, BaseEpochAnalysis | None]] = []
        for config, epoch_id in jobs:
            acqs = self.epochs[epoch_id]
            epoch_class = AnalysisRegistry.get_epoch(config.analysis_key())
            kept = {
                k: v
                for k, v in acqs.items()
                if k not in self.rejected and epoch_class.accepts(v)
            }
            analyzer = None
            if kept or not acqs:
                analyzer = epoch_class(config)
                analyzer.load_acquisitions(epoch_id, kept)
            analyzers.append((config.analysis_key(), epoch_id, analyzer))

        todo = [(a, int(k)) for _, _, a in analyzers if a for k in a._acquisitions]
        for count, (analyzer, acq_number) in enumerate(todo):
            if self._cancelled.is_set():
                self.callback_func("Analysis cancelled")
                return False
            self._analyze_one(analyzer, acq_number)
            self.callback_func(f"Analyzed {count + 1} of {len(todo)}")

        self._warn_discarded_edits([(key, epoch) for key, epoch, _ in analyzers])
        for analysis_key in {key: None for key, _, _ in analyzers}:
            results: dict[int, BaseEpochAnalysis | None] = {
                **self.analysis.get(analysis_key, {}),
                **{epoch: a for key, epoch, a in analyzers if key == analysis_key},
            }
            self.analysis[analysis_key] = {
                i: a for i in self.epochs if (a := results.get(i)) is not None
            }
        return True

    def _warn_discarded_edits(self, replaced: list[tuple[str, int]]) -> None:
        edited = {
            number
            for analysis_key, epoch_id in replaced
            if (old := self.analysis.get(analysis_key, {}).get(epoch_id)) is not None
            for number, acq in old._acquisitions.items()
            if acq.edited
        }
        if edited:
            warnings.warn(
                f"Acquisitions {sorted(edited, key=int)}: analyzed again, hand edits "
                "are discarded",
                UserWarning,
                stacklevel=4,
            )

    def get_all_data(self) -> dict[str, dict[int, dict[str, pd.DataFrame]]]:
        """Compute epoch features for every analyzed epoch.

        Returns:
            dict: ``{analysis_key: {epoch_id: analysis.df_dict}}`` where
            ``df_dict`` maps table names (e.g. ``"Acq Parameters"``) to
            dataframes. Returns an empty dict when nothing was analyzed.
            Rejected acquisitions are left out, and so are epochs without any
            other. Only epochs that changed since the last call are recomputed.
        """
        self._share_rejected()
        output: dict[str, dict[int, dict[str, pd.DataFrame]]] = {}
        for analysis_key, analyzed_epochs in self.analysis.items():
            output[analysis_key] = {}
            for epoch_id, analyzer in analyzed_epochs.items():
                if analyzer._acquisitions and not analyzer.accepted_acquisitions():
                    continue
                analyzer.features()
                output[analysis_key][epoch_id] = analyzer.df_dict
        return output
