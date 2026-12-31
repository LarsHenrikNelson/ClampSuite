from dataclasses import dataclass, field

import pandas as pd

from ...functions.utilities import map_keys
from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig
from ..registry import register_epoch, register_epoch_config
from ..spikes import SpikeEpochAnalysis, is_ramp
from .acq import RampAcquisition, RampAcquisitionConfig


@register_epoch_config
@dataclass(frozen=True)
class RampConfig(BaseConfig):
    """Configuration for ramp epoch and acquisition analysis.

    Serves as the single source of truth for ramp analysis parameters.
    Instances are immutable and can be used for GUI generation and passed
    through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            spike detection and the resistance and time constant fits.
    """

    # Acquisition-level parameters
    acquisition_config: RampAcquisitionConfig = field(
        default_factory=RampAcquisitionConfig
    )

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "ramp"


@register_epoch
@dataclass
class RampEpoch(SpikeEpochAnalysis[RampConfig]):
    """Aggregates current ramps into epoch-level features.

    ``df_dict`` has five tables: ``Spike Parameters`` (one row per spike), ``Acq
    Parameters`` (with the first spike of each acquisition), ``Firing Rate`` (one row
    per inter-spike interval), ``IV Curve`` (1 ms bins up to the first spike) and
    ``Epoch Parameters``. See ``RampAcquisition`` for the measurements.

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: RampConfig = field(default_factory=RampConfig)

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "ramp"

    @classmethod
    def accepts(cls, acq_data: AcquisitionData) -> bool:
        """Only acquisitions whose first pulse is a current ramp."""
        return is_ramp(acq_data)

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``RampAcquisition`` instances.

        Acquisitions without a ramp are skipped, see :meth:`accepts`.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions to analyze.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            if self.accepts(value):
                self._acquisitions[key] = RampAcquisition(acq_data=value)

    def _build_tables(self) -> None:
        if not self._acquisitions:
            return
        self.create_raw_data()
        self.get_acq_features()
        self.create_curves()
        self.get_epoch_features()

    def create_curves(self) -> None:
        """Generates the ``Firing Rate`` and ``IV Curve`` tables."""
        rates = []
        ivs = []
        for acq in self.accepted_acquisitions().values():
            if not isinstance(acq, RampAcquisition):
                continue
            for tables, values in ((rates, acq.firing_rate()), (ivs, acq.iv_data())):
                table = pd.DataFrame(values).rename(columns=map_keys(values))
                table.insert(0, "Epoch", acq.acq_data.epoch)
                table.insert(1, "Acq Number", acq.acq_data.acq_number)
                table.insert(2, "Cycle", acq.acq_data.cycle)
                tables.append(table)
        self.df_dict["Firing Rate"] = pd.concat(rates, ignore_index=True)
        self.df_dict["IV Curve"] = pd.concat(ivs, ignore_index=True)

    def get_epoch_features(self) -> None:
        """Generates the one-row ``Epoch Parameters`` table.

        Every value is the mean of the first spiking acquisition of each cycle, so
        the ramp speed, tau and lag belong to the ramps that give the rheobase.
        Later ramps of a cycle can start close to or above threshold. When no
        acquisition has spikes, all of them are averaged.
        """
        acqs = self.df_dict["Acq Parameters"]
        spiking = acqs[acqs["Spike Count"] > 0]
        first = spiking.loc[spiking.groupby("Cycle")["Acq Number"].idxmin()]
        used = acqs if first.empty else first
        table = (
            used.drop(columns=["Epoch", "Acq Number", "Cycle", "Spike Number"])
            .mean(numeric_only=True)
            .to_frame()
            .T
        )
        table.insert(0, "Epoch", acqs["Epoch"].iloc[0])
        table.insert(1, "Acquisitions", len(acqs))
        table.insert(2, "Spiking Acquisitions", len(spiking))
        self.df_dict["Epoch Parameters"] = table
