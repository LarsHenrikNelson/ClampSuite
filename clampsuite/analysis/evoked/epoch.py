from dataclasses import dataclass, field

import pandas as pd

from ...loader.acquisition_data import AcquisitionData
from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
from .acq import EvokedPSCAcquisition, EvokedPSCAcquisitionConfig


@register_epoch_config
@dataclass(frozen=True)
class EvokedPSCConfig(BaseConfig):
    """Configuration for evoked PSC epoch and acquisition analysis.

    Serves as the single source of truth for evoked PSC analysis
    parameters. Instances are immutable and can be used for GUI
    generation and passed through ``ExpManager``.

    Attributes:
        acquisition_config: Parameters controlling per-acquisition
            evoked PSC analysis.
    """

    # Acquisition-level parameters
    acquisition_config: EvokedPSCAcquisitionConfig = field(
        default_factory=EvokedPSCAcquisitionConfig
    )

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"


@register_epoch
@dataclass
class EvokedPSCEpoch(BaseEpochAnalysis[EvokedPSCConfig]):
    """Aggregates evoked PSC acquisitions into epoch-level features.

    ``df_dict`` has three tables: ``Pulse Parameters`` (one row per pulse and
    acquisition), ``Acq Parameters`` and ``Epoch Parameters`` (one row per pulse).

    Attributes:
        config: Configuration for acquisition- and epoch-level
            analysis parameters.
    """

    config: EvokedPSCConfig = field(default_factory=EvokedPSCConfig)

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"

    def load_acquisitions(
        self, epoch_id: int, acquisitions: dict[int, AcquisitionData]
    ):
        """Loads the acquisitions and creates ``EvokedPSCAcquisition`` instances.

        Args:
            epoch_id (int): Epoch that the acquisitions belong to.
            acquisitions (dict[int, AcquisitionData]): Acquisitions to analyze.
        """
        self.epoch_id = epoch_id
        for key, value in acquisitions.items():
            self._acquisitions[key] = EvokedPSCAcquisition(acq_data=value)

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

        Acquisitions with a different direction or different pulse times are
        averaged separately. ``Amplitude (pA)`` and ``Charge (fC)`` include
        failures; latencies, rises and decays only exist for responses. ``Amplitude
        Ratio`` is the ratio of the mean amplitudes, because the mean of the ratios
        of single acquisitions is too high when amplitudes vary.
        """
        time = "Time After First Pulse (ms)"
        # Pulse times that differ by less than 10 us are the same protocol.
        protocol = pulse_params.groupby("Acq Number")[time].transform(
            lambda times: str(tuple(times.round(2)))
        )
        rows = []
        groups = pulse_params["Direction"] + protocol
        for _, group in pulse_params.groupby(groups, sort=False):
            direction = group["Direction"].iloc[0]
            by_pulse = group.drop(
                columns=["Acq Number", "Direction", "Amplitude Ratio"]
            ).groupby("Pulse")
            table = by_pulse.mean().rename(columns={"Failure": "Failure Rate"})
            amplitude = table["Amplitude (pA)"]
            # Without a single response to the first pulse the ratio is noise.
            answered = table["Failure Rate"].iloc[0] < 1
            table.insert(
                table.columns.get_loc("Amplitude (pA)") + 1,
                "Amplitude Ratio",
                amplitude / (amplitude.iloc[0] if answered else float("nan")),
            )
            table.insert(
                table.columns.get_loc("Latency (ms)") + 1,
                "Latency SD (ms)",
                by_pulse["Latency (ms)"].std(),
            )
            table = table.reset_index()
            table.insert(0, "Direction", direction)
            table.insert(1, "Acquisitions", by_pulse.size().to_numpy())
            rows.append(table)
        return pd.concat(rows, ignore_index=True)
