from dataclasses import dataclass

import pandas as pd

from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
from .acq import ChirpAcquisition, ChirpAcquisitionConfig


@register_epoch_config
@dataclass(frozen=True)
class ChirpConfig(BaseConfig):
    """Configuration for chirp epoch and acquisition analysis.

    Serves as the single source of truth for chirp analysis
    parameters. Instances are immutable and can be used for GUI
    generation and passed through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            chirp analysis.
    """

    # Acquisition-level parameters
    acquisition_config: ChirpAcquisitionConfig

    @staticmethod
    def analysis_key() -> str:
        return "chirp"


@register_epoch
@dataclass
class ChirpEpoch(BaseEpochAnalysis[ChirpConfig]):
    """Aggregates chirp acquisitions into epoch-level features.

    A ``ChirpEpoch`` represents one chirp stimulation
    protocol (e.g. a family of chirp sweeps) and computes
    summary statistics across all acquisitions in that protocol,
    including frequency response and impedance.

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: ChirpConfig

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "chirp"

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``ChirpAcquisition`` instances.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions used for the
            chirp analysis.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            temp = ChirpAcquisition(acq_data=value)
            self._acquisitions[key] = temp

    def _build_tables(self) -> None:
        """Builds ``Acq Parameters``, ``Frequency`` and ``Epoch Parameters``."""
        acq_params = []
        frequency_params = []
        for value in self.accepted_acquisitions().values():
            acq_data, frequency_data = value.data()
            acq_params.append(acq_data)
            frequency_params.append(pd.DataFrame(frequency_data))
        self.df_dict["Acq Parameters"] = pd.DataFrame(acq_params)
        self.df_dict["Frequency"] = pd.concat(frequency_params)
        self.df_dict["Epoch Parameters"] = (
            self.df_dict["Acq Parameters"].mean().to_frame().T
        )
