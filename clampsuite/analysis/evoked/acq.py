from dataclasses import dataclass

from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class EvokedPSCAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration for evoked PSC acquisition analysis."""

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"


@register_acquisition
class EvokedPSCAcquisition(BaseAcquisitionAnalysis):
    """Evoked PSC acquisition analysis class."""

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "evoked_psc"
