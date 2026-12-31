import warnings
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ...functions.utilities import map_keys
from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
from .acq import (
    PostSynapticAcquisition,
    PostSynapticAcquisitionConfig,
    _mean_and_log_mean,
)


@register_epoch_config
@dataclass(frozen=True)
class PostSynapticConfig(BaseConfig):
    """Configuration for postsynaptic epoch and acquisition analysis.

    Serves as the single source of truth for postsynaptic analysis
    parameters. Instances are immutable and can be used for GUI
    generation and passed through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            event detection and feature extraction.
        curve_fit_decay: Deprecated and ignored. Passing it gives a
            ``FutureWarning``. It will be removed in a future release. Set
            ``curve_fit_decay`` in ``acquisition_config`` to fit the decays.
    """

    # Acquisition-level parameters
    acquisition_config: PostSynapticAcquisitionConfig = field(
        default_factory=PostSynapticAcquisitionConfig
    )

    curve_fit_decay: InitVar[Literal[0, 1, 2] | None] = None

    def __post_init__(self, curve_fit_decay: Literal[0, 1, 2] | None):
        if curve_fit_decay is not None:
            warnings.warn(
                "The setting curve_fit_decay of PostSynapticConfig is ignored and will "
                "be removed in a future release. Set it in acquisition_config.",
                FutureWarning,
                stacklevel=3,
            )

    @staticmethod
    def analysis_key() -> str:
        return "psc"


@register_epoch
@dataclass
class PostSynapticEpoch(BaseEpochAnalysis):
    """Aggregates PSC acquisitions into epoch-level features.

    A ``PostSynapticEpoch`` represents one long or many small recordings and computes
    summary statistics across all aquisitions.

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: PostSynapticConfig = field(default_factory=PostSynapticConfig)

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "psc"

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``PostSynapticAcquisition`` instances.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions used for the
            postsynaptic analysis.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            temp = PostSynapticAcquisition(acq_data=value)
            self._acquisitions[key] = temp

    def analyze(self, event_positions: Mapping[int, ArrayLike] | None = None):
        """Analyzes the acquisitions in the epoch.

        Args:
            event_positions (Mapping[int, ArrayLike], optional): Given event
            positions per acquisition number, measured instead of detected (see
            ``PostSynapticAcquisition.analyze``). Acquisitions without an entry
            are detected as usual.
        """
        positions = event_positions or {}
        unknown = sorted(set(positions) - set(self._acquisitions))
        if unknown:
            raise ValueError(f"Acquisitions {unknown} are not in epoch {self.epoch_id}")
        for key in self._acquisitions:
            self.analyze_acquisition(key, event_positions=positions.get(key))

    def _build_tables(self) -> None:
        self.create_raw_data()
        self.get_features()

    def create_raw_data(self):
        """Generates the ``Event Parameters`` and ``Acq Parameters`` dataframes from
        the raw acquisitions
        """
        event_params = []
        acq_params = []
        for value in self.accepted_acquisitions().values():
            acq_data, event_data = value.data()
            event_params.append(pd.DataFrame(event_data))
            acq_params.append(acq_data)

        acq_params = pd.DataFrame(acq_params)
        key_mapping = map_keys(acq_params.columns)
        acq_params = acq_params.rename(columns=key_mapping)

        event_params = pd.concat(event_params)
        key_mapping = map_keys(event_params.columns)
        event_params = event_params.rename(columns=key_mapping)

        self.df_dict["Event Parameters"] = event_params
        self.df_dict["Acq Parameters"] = acq_params

    def events(self) -> tuple[np.ndarray, np.ndarray]:
        """Compiles all events in each acquisition.

        Returns:
            tuple[np.ndarray, np.ndarray]: PSC events, one row per event; empty
            arrays when no acquisition has events.
        """
        x = []
        y = []
        for value in self.accepted_acquisitions().values():
            assert isinstance(value, PostSynapticAcquisition)
            x_, y_ = value.events()
            # Acquisitions without events return 1-D empty arrays that cannot be
            # stacked with the 2-D event arrays.
            if y_.size == 0:
                continue
            x.append(x_)
            y.append(y_)
        if not y:
            return np.array([]), np.array([])
        x = np.concat(x)
        y = np.concat(y)
        return x, y

    def avg_event(self, scale: bool = False) -> np.ndarray:
        """Creates an average PSC event.

        Args:
            scale (bool, optional): _description_. Defaults to False.

        Returns:
            np.ndarray: Average PSC event; empty when there are no events.
        """
        _, y = self.events()
        if y.size == 0:
            return y
        if scale:
            ymin = y[:, :150].min(axis=1, keepdims=True)
            ymax = y[:, :150].max(axis=1, keepdims=True)
            y = (y - ymin) / (ymax - ymin)
        y = y.mean(axis=0)
        return y

    def get_features(self):
        """Creates the ``Epoch Parameters`` dataframe"""
        event_params = self.df_dict["Event Parameters"]
        acq_params = self.df_dict["Acq Parameters"]
        if event_params.empty:
            # No acquisition had events: there are no event features to average.
            ep_data = pd.DataFrame(index=pd.RangeIndex(1))
            iei = np.array([])
        else:
            ep_data = event_params.mean().to_frame().T
            ep_data = ep_data.drop(columns=["Acq Number"])
            iei = event_params.groupby("Acq Number")["Peak (ms)"].diff().values
            iei = iei[~np.isnan(iei)]
        ep_data["IEI (ms)"], ep_data["exp(log(IEI (ms)))"] = _mean_and_log_mean(iei)
        ep_data["Freq (Hz)"] = np.mean(acq_params["Freq (Hz)"])
        ep_data["Total time (s)"] = acq_params["Acq Length (s)"].sum()
        self.df_dict["Epoch Parameters"] = ep_data
