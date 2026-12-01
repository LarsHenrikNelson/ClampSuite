from dataclasses import dataclass

from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class LFPAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration for LFP acquisition analysis."""

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"


@register_acquisition
class LFPAcquisition(BaseAcquisitionAnalysis):
    """LFP acquisition analysis class."""

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "lfp"
