from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import fft

from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition


@register_acq_config
@dataclass(frozen=True)
class ChirpAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration class for chirp acquisition analysis.

    Attributes:
        chirp: The chirp used for the stimulus. Can be a numpy array, Path or str. Path
        or str must be to a .atf file. If .atf file is provided acquisition number will
        automatically be mapped to chirp sequence used in the .atf file.
        f0: The starting frequency of the chirp.
        f1: The ending frequency of the chirp.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "chirp"

    chirp: np.ndarray | Path | str
    f0: float
    f1: float


@register_acquisition
@dataclass
class ChirpAcquisition(BaseAcquisitionAnalysis):
    """Chirp acquisition analysis class

    Attributes:
        acq_data: Raw acquisition data and metadata (inherited from
            ``BaseAcquisitionAnalysis``), including pulse timing and
            sampling rate.
    """

    @staticmethod
    def analysis_key() -> str:
        """Analysis key for the registry identification

        Returns:
            str: Key
        """
        return "chirp"

    def __post_init__(self):
        self._analysis_variables["q"] = np.nan
        self._analysis_variables["frequency_hz"] = np.nan
        self._analysis_variables["impedance_MOhm"] = np.nan
        self.config: ChirpAcquisitionConfig | None = None
        self._spectrum: tuple[np.ndarray, np.ndarray] | None = None

    def _load_chirp(self, chirp: np.ndarray | Path | str) -> np.ndarray:
        """Loads the chirp stimulus as a 2D array (samples x acquisitions).

        Args:
            chirp: Array, or path to an .atf file (time column is dropped).

        Returns:
            np.ndarray: 2D stimulus array. A 1D array is treated as a single chirp
            shared by every acquisition.
        """
        if isinstance(chirp, (Path, str)):
            chirp = np.loadtxt(Path(chirp), delimiter="	", skiprows=3)[:, 1:]
        chirp = np.asarray(chirp, dtype=float)
        if chirp.ndim == 1:
            chirp = chirp[:, None]
        return chirp

    def _chirp_for_acq(self, chirp: np.ndarray) -> np.ndarray:
        """Selects the chirp column for this acquisition number."""
        if chirp.shape[1] == 1:
            return chirp[:, 0]
        column = self.acq_data.acq_number - 1
        if not 0 <= column < chirp.shape[1]:
            raise ValueError(
                f"Acquisition {self.acq_data.acq_number} has no matching chirp "
                f"column (chirp has {chirp.shape[1]} columns)."
            )
        return chirp[:, column]

    def analyze(self, config: ChirpAcquisitionConfig) -> None:
        """Computes the impedance profile and its summary features.

        Args:
            config (ChirpAcquisitionConfig): Chirp stimulus and the frequency band
                (``f0`` to ``f1``) to analyze.

        Raises:
            ValueError: If ``f0 >= f1``, the band contains no frequency bins, or
                the chirp has no column for this acquisition.
        """
        self._analysis_done()
        self.config = config
        self._spectrum = None
        freqs, z = self.z()
        self["q"] = z.max() / z[0]

        indx = np.argmax(z)
        self["frequency_hz"] = freqs[indx]
        self["impedance_MOhm"] = z[indx]

    def z_complex(self) -> tuple[np.ndarray, np.ndarray]:
        """Complex impedance from the cross-spectral density.

        ``Z(f) = conj(C(f)) * A(f) / |C(f)|^2``: the cross-spectrum of the chirp
        current ``C`` and the voltage response ``A`` over the chirp power spectrum.
        The response is assumed to be mV and the chirp pA, so the result is scaled
        by 1000 to MOhm.

        Returns:
            tuple[np.ndarray, np.ndarray]: Frequencies (Hz) inside the
            ``f0``-``f1`` band and the complex impedance (MOhm) at those
            frequencies.

        Raises:
            ValueError: If the config is not loaded, the band is invalid or empty,
                or the chirp has no column for this acquisition.
        """
        if self.config is None:
            raise ValueError("Config not loaded. Analyze data first.")
        if self._spectrum is not None:
            return self._spectrum
        if not self.config.f0 < self.config.f1:
            raise ValueError(
                f"f0 ({self.config.f0}) must be less than f1 ({self.config.f1})."
            )
        chirp = self._chirp_for_acq(self._load_chirp(self.config.chirp))
        acquisition = self.acq_data.acquisition
        size = min(acquisition.size, chirp.size)
        acquisition = acquisition[:size]
        chirp = chirp[:size]

        fastest = fft.next_fast_len(size)
        c_fft = fft.rfft(chirp, n=fastest)
        a_fft = fft.rfft(acquisition, n=fastest)
        freqs = fft.rfftfreq(fastest, 1 / self.acq_data.fs)
        mask = (freqs > self.config.f0) & (freqs < self.config.f1)
        if not mask.any():
            raise ValueError(
                f"No frequency bins between f0={self.config.f0} and "
                f"f1={self.config.f1} Hz (frequency resolution "
                f"{self.acq_data.fs / fastest:.4g} Hz, Nyquist "
                f"{self.acq_data.fs / 2:.4g} Hz)."
            )
        c_fft, a_fft = c_fft[mask], a_fft[mask]
        z = np.conj(c_fft) * a_fft / np.abs(c_fft) ** 2 * 1000
        self._spectrum = (freqs[mask], z)
        return self._spectrum

    def z(self) -> tuple[np.ndarray, np.ndarray]:
        """Impedance magnitude inside the ``f0``-``f1`` band.

        Returns:
            tuple[np.ndarray, np.ndarray]: Frequencies (Hz) and ``|Z|`` (MOhm).
        """
        freqs, z = self.z_complex()
        return freqs, np.abs(z)

    def data(
        self, output_type: Literal["ms", "samples"] = "ms", format_keys: bool = False
    ) -> tuple[dict, dict]:
        """Returns the acquisition features and the impedance profile.

        Args:
            output_type: Unused; kept for the ``BaseAcquisitionAnalysis`` signature.
            format_keys: Convert the feature keys to display names.

        Returns:
            tuple[dict, dict]: Scalar features (``q``, ``frequency_hz``,
            ``impedance_MOhm``) and the ``acq_number``/``frequency_hz``/
            ``impedance_MOhm`` arrays (one row per frequency bin).
        """
        acq_data = self._analysis_variables.copy()
        freqs, z = self.z()
        freq_data = {
            "acq_number": np.full(freqs.size, self.acq_data.acq_number),
            "frequency_hz": freqs,
            "impedance_MOhm": z,
        }
        if format_keys:
            key_mapper = map_keys(acq_data.keys())
            acq_data = {key_mapper[k]: v for k, v in acq_data.items()}
        return acq_data, freq_data
