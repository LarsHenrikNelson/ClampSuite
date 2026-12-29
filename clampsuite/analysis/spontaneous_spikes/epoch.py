from dataclasses import dataclass, field

import pandas as pd

from ...functions.utilities import map_keys
from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
from .acq import SpontaneousSpikeAcquisition, SpontaneousSpikeAcquisitionConfig


@register_epoch_config
@dataclass(frozen=True)
class SpontaneousSpikeConfig(BaseConfig):
    """Configuration for spontaneous spike epoch and acquisition analysis.

    Instances are immutable and can be used for GUI generation and passed
    through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            spike detection and feature extraction.
    """

    # Acquisition-level parameters
    acquisition_config: SpontaneousSpikeAcquisitionConfig = field(
        default_factory=SpontaneousSpikeAcquisitionConfig
    )

    @staticmethod
    def analysis_key() -> str:
        return "spontaneous_spikes"


@register_epoch
@dataclass
class SpontaneousSpikeEpoch(BaseEpochAnalysis[SpontaneousSpikeConfig]):
    """Collects spontaneous (loose-patch) spike acquisitions into epoch tables.

    ``features()`` builds an ``Acq Parameters`` table (one row per acquisition)
    and a ``Spike Parameters`` table (one row per spike, with its
    ``Acq Number``).

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: SpontaneousSpikeConfig = field(default_factory=SpontaneousSpikeConfig)

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "spontaneous_spikes"

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``SpontaneousSpikeAcquistion`` instances.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions used for the
            spontaneous spike analysis.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            temp = SpontaneousSpikeAcquisition(acq_data=value)
            self._acquisitions[key] = temp

    def _build_tables(self) -> None:
        """Builds the ``Acq Parameters`` and ``Spike Parameters`` tables."""
        spk_params = []
        acq_params = []
        for value in self.accepted_acquisitions().values():
            acq_data, spk_data = value.data()
            spk_params.append(pd.DataFrame(spk_data))
            acq_params.append(acq_data)

        spk_params = (
            pd.concat(spk_params, ignore_index=True) if spk_params else (pd.DataFrame())
        )
        key_mapping = map_keys(spk_params.columns)
        spk_params = spk_params.rename(columns=key_mapping)

        acq_params = pd.DataFrame(acq_params)
        key_mapping = map_keys(acq_params.columns)
        acq_params = acq_params.rename(columns=key_mapping)

        self.df_dict["Acq Parameters"] = acq_params
        self.df_dict["Spike Parameters"] = spk_params
