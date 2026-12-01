from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..analysis.base import BaseConfig, BaseEpochAnalysis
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
    """

    def __init__(self):
        self.analysis_config: list[BaseConfig] = []
        self.analysis: dict[str, dict[int, BaseEpochAnalysis]] = {}
        self.preprocessing_params: list[Preprocessor] = []
        self.epochs: dict[int, dict[int, AcquisitionData]] = {}
        self.loader: BaseLoader | None = None
        self.callback_func: Callable = print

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

    def add_analyses(self, param_type: list[BaseConfig]) -> None:
        """Add epoch analysis config instances to be run by ``analyze``."""
        self.analysis_config.extend(param_type)

    def add_preprocessor(
        self, preprocessor: Preprocessor | list[Preprocessor]
    ) -> None:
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

    def analyze(self) -> None:
        """Run every configured analysis on all loaded epochs.

        For each analysis config, one epoch analyzer per epoch is created
        from the registry, filled with the epoch's acquisitions and
        analyzed. Results are stored under the analysis string key as
        ``{analysis_key: {epoch_id: epoch analysis}}``.
        """
        for cfg in self.analysis_config:
            analysis_key = cfg.analysis_key()
            epoch_analysis = AnalysisRegistry.get_epoch(analysis_key)
            analyzed_epochs: dict[int, BaseEpochAnalysis] = {}
            for epoch_id, acqs in self.epochs.items():
                analyzer = epoch_analysis(cfg)
                analyzer.load_acquisitions(epoch_id, acqs)
                analyzer.analyze()
                analyzed_epochs[epoch_id] = analyzer
            self.analysis[analysis_key] = analyzed_epochs

    def get_all_data(self) -> dict[str, dict[int, dict[str, pd.DataFrame]]]:
        """Compute epoch features for every analyzed epoch.

        Returns:
            dict: ``{analysis_key: {epoch_id: analysis.df_dict}}`` where
            ``df_dict`` maps table names (e.g. ``"Acq Parameters"``) to
            dataframes. Returns an empty dict when nothing was analyzed.
        """
        output: dict[str, dict[int, dict[str, pd.DataFrame]]] = {}
        for analysis_key, analyzed_epochs in self.analysis.items():
            output[analysis_key] = {}
            for epoch_id, analyzer in analyzed_epochs.items():
                analyzer.features()
                output[analysis_key][epoch_id] = analyzer.df_dict
        return output
