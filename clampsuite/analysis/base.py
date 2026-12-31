import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import numpy as np
import pandas as pd

from ..loader import AcquisitionData

PlotOutput = tuple[np.ndarray, np.ndarray]


@dataclass
class BaseAcquisitionAnalysis(ABC):
    """Base class for per-acquisition analysis."""

    acq_data: AcquisitionData
    _analysis_variables: dict[str, Any] = field(default_factory=dict)

    # Class defaults, not dataclass fields: subclasses override __post_init__.
    _revision = 0
    _edited = False

    @property
    def edited(self) -> bool:
        """Whether results were edited by hand since the last analysis."""
        return self._edited

    def _analysis_done(self) -> None:
        """Call just before ``analyze`` stores new results."""
        if self._edited:
            warnings.warn(
                f"Acquisition {self.acq_data.acq_number}: analyzed again, "
                "hand edits are discarded",
                UserWarning,
                stacklevel=3,
            )
        self._edited = False
        self._revision += 1

    def _check_trace_unchanged(self, analyzed: np.ndarray) -> None:
        """Raise if the trace is no longer the one that was analyzed."""
        current = self.acq_data.acquisition
        if current is not analyzed and not np.array_equal(current, analyzed):
            raise ValueError(
                f"Acquisition {self.acq_data.acq_number}: the trace changed since the "
                "last analysis. Analyze it again before editing."
            )

    def _edit_done(self) -> None:
        """Call after a hand edit changed the results."""
        self._edited = True
        self._revision += 1

    @staticmethod
    @abstractmethod
    def analysis_key() -> str: ...

    @abstractmethod
    def analyze(self, *args, **kwargs) -> None:
        """Run analysis on a single acquisition."""

    @abstractmethod
    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict] | dict:
        """Return the data for this acquisition."""

    def __getitem__(self, index):
        return self._analysis_variables[index]

    def __setitem__(self, index, value):
        if index in self._analysis_variables:
            self._analysis_variables[index] = value
        else:
            raise KeyError(f"Key {index} not found in analysis variables.")

    def update(self, dictionary: dict):
        for key, value in dictionary:
            self[key] = value

    def acquisition(self) -> PlotOutput:
        return np.arange(
            self.acq_data.acquisition.size
        ) / self.acq_data.s_r_c, self.acq_data.acquisition


@dataclass(frozen=True)
class BaseAcquisitionConfig(ABC):
    """Base class for analysis parameters."""

    @staticmethod
    @abstractmethod
    def analysis_key() -> str: ...


@dataclass(frozen=True)
class BaseConfig(ABC):
    """Base class for analysis parameters."""

    acquisition_config: BaseAcquisitionConfig

    @staticmethod
    @abstractmethod
    def analysis_key() -> str: ...


ConfigT = TypeVar("ConfigT", bound=BaseConfig)


@dataclass
class BaseEpochAnalysis(ABC, Generic[ConfigT]):
    """Base class for epoch analysis"""

    config: ConfigT

    def __post_init__(self):
        self._acquisitions: dict[str | int, BaseAcquisitionAnalysis] = {}
        self.epoch_id: int = 0
        self.df_dict: dict[str, pd.DataFrame] = {}
        self.rejected: set[str | int] = set()
        self._built_from: tuple | None = None

    @staticmethod
    @abstractmethod
    def analysis_key() -> str: ...

    @classmethod
    def accepts(cls, acq_data: AcquisitionData) -> bool:
        """Whether this analysis can analyze an acquisition.

        ``ExpManager`` leaves out acquisitions that are not accepted.
        """
        return True

    def analyze(self):
        """Analyzes the acquistions in an epoch."""
        for key in self._acquisitions:
            self.analyze_acquisition(key)

    def analyze_acquisition(
        self,
        acq_number: str | int,
        config: BaseAcquisitionConfig | None = None,
        **kwargs,
    ) -> None:
        """Analyze one acquisition of the epoch.

        Args:
            acq_number: Acquisition number.
            config: Settings for this acquisition only. ``None`` uses the
                epoch's ``config.acquisition_config``.
            **kwargs: Passed on to the acquisition's ``analyze``.
        """
        if config is None:
            config = self.config.acquisition_config
        self._acquisitions[acq_number].analyze(config, **kwargs)
        self._built_from = None

    def accepted_acquisitions(self) -> dict[str | int, BaseAcquisitionAnalysis]:
        """The acquisitions that are not in ``rejected``."""
        return {k: v for k, v in self._acquisitions.items() if k not in self.rejected}

    @abstractmethod
    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Load acquisitions"""

    def features(self) -> None:
        """Build the tables in ``df_dict`` from the accepted acquisitions.

        Does nothing when no acquisition was analyzed, edited, rejected or restored
        since the last call. ``df_dict`` is empty when every acquisition is
        rejected.
        """
        accepted = self.accepted_acquisitions()
        built_from = (self.config, {k: v._revision for k, v in accepted.items()})
        if (
            self._built_from is not None
            and self._built_from[0] is self.config
            and self._built_from[1] == built_from[1]
        ):
            return
        self.df_dict = {}
        self._built_from = None
        if accepted or not self._acquisitions:
            self._build_tables()
        self._built_from = built_from

    @abstractmethod
    def _build_tables(self) -> None:
        """Fill ``df_dict`` from ``accepted_acquisitions()``. The tables are specific
        to the analysis.
        """
