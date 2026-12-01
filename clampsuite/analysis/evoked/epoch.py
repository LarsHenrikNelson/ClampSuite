from dataclasses import dataclass, field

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