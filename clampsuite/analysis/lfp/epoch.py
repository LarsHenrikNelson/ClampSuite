from dataclasses import dataclass, field

import pandas as pd

from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
from ..stimulus import pulse_protocols
from .acq import LFPAcquisition, LFPAcquisitionConfig


@register_epoch_config
@dataclass(frozen=True)
class LFPConfig(BaseConfig):
    """Configuration for LFP epoch and acquisition analysis.

    Serves as the single source of truth for LFP analysis
    parameters. Instances are immutable and can be used for GUI
    generation and passed through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            LFP analysis.
    """

    # Acquisition-level parameters
    acquisition_config: LFPAcquisitionConfig = field(
        default_factory=LFPAcquisitionConfig
    )

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"


@register_epoch
@dataclass
class LFPEpoch(BaseEpochAnalysis[LFPConfig]):
    """Aggregates LFP acquisitions into epoch-level features.

    ``df_dict`` has three tables: ``Pulse Parameters`` (one row per pulse and
    acquisition), ``Acq Parameters`` and ``Epoch Parameters`` (one row per pulse).

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: LFPConfig = field(default_factory=LFPConfig)

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``LFPAcquisition`` instances.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions to analyze.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            self._acquisitions[key] = LFPAcquisition(acq_data=value)

    def _build_tables(self) -> None:
        acqs = []
        pulses = []
        for value in self.accepted_acquisitions().values():
            acq_data, pulse_data = value.data(format_keys=True)
            acqs.append(acq_data)
            pulses.append(pd.DataFrame(pulse_data))
        if not acqs:
            return
        pulse_params = pd.concat(pulses, ignore_index=True)
        self.df_dict["Pulse Parameters"] = pulse_params
        self.df_dict["Acq Parameters"] = pd.DataFrame(acqs)
        self.df_dict["Epoch Parameters"] = self._epoch_table(pulse_params)

    @staticmethod
    def _epoch_table(pulse_params: pd.DataFrame) -> pd.DataFrame:
        """Average every pulse over the acquisitions.

        Acquisitions with different pulse times are averaged separately. Averages
        only include what was found; the ``Found`` columns are the fractions of the
        acquisitions. Ratios are ratios of means, because the mean of the ratios of
        single acquisitions is too high when the denominator varies. The slope is
        divided by the fiber volley of the same acquisitions.
        """
        ratios = {
            "Field Potential Ratio": "Field Potential (mV)",
            "Slope Ratio": "Slope (mV/ms)",
        }
        slope, volley = "Slope (mV/ms)", "Fiber Volley (mV)"
        rows = []
        for _, group in pulse_params.groupby(pulse_protocols(pulse_params), sort=False):
            by_pulse = group.drop(columns="Acq Number").groupby("Pulse")
            table = by_pulse.mean()
            for ratio, column in ratios.items():
                table[ratio] = table[column] / table[column].iloc[0]
            both = group.dropna(subset=[slope, volley]).groupby("Pulse")
            table["Slope Per Fiber Volley"] = both[slope].mean() / both[volley].mean()
            table = table.reset_index()
            table.insert(0, "Acquisitions", by_pulse.size().to_numpy())
            rows.append(table)
        return pd.concat(rows, ignore_index=True)
