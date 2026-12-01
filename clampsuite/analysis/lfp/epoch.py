from dataclasses import dataclass, field

from ..base import BaseConfig, BaseEpochAnalysis
from ..registry import register_epoch, register_epoch_config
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