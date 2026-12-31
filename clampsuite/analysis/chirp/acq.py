import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import fft

from ...functions.utilities import map_keys
from ..base import BaseAcquisitionAnalysis, BaseAcquisitionConfig
from ..registry import register_acq_config, register_acquisition


@lru_cache(maxsize=4)
def _read_atf(path: Path, modified: int) -> tuple[np.ndarray, float | None]:
    """Signals and sampling rate of an .atf file, read once for all sweeps.

    Args:
        path: The file.
        modified: Modification time, so that a changed file is read again.

    Returns:
        tuple[np.ndarray, float | None]: Signals (samples x columns) and the
        sampling rate in Hz, or ``None`` if the time column does not give one.
    """
    table = np.loadtxt(path, delimiter="\t", skiprows=3, ndmin=2)
    table.flags.writeable = False
    time = table[:, 0]
    # Some files have a time of 0 until the stimulus starts. The mean step after
    # that is not affected by rounded time stamps, unlike single steps.
    steps = np.flatnonzero(np.diff(time) > 0)
    fs = None
    if steps.size:
        first = steps[0]
        fs = float((time.size - 1 - first) / (time[-1] - time[first]))
        with open(path) as file:
            titles = [file.readline() for _ in range(3)][2]
        if "ms" in titles.split("\t")[0].lower():
            fs *= 1000
    return table[:, 1:], fs


def smooth_spectrum(spectrum: np.ndarray, resolution: float, width: float):
    """Weighted average over neighboring frequencies.

    Args:
        spectrum: Cross or power spectrum from 0 Hz on (real signals, so negative
            frequencies are the complex conjugate).
        resolution: Distance between two frequencies in Hz.
        width: Total width of the Hann window in Hz. Nothing is changed when it
            does not reach the neighboring frequencies.
    """
    n = min(int(width / 2 / resolution), spectrum.size - 1)
    if n < 1:
        return spectrum
    offsets = np.arange(-n, n + 1) * resolution
    weights = 1 + np.cos(2 * np.pi * offsets / width)
    padded = np.concatenate([np.conj(spectrum[n:0:-1]), spectrum, np.zeros(n)])
    return np.convolve(padded, weights / weights.sum(), mode="valid")


def impedance(
    freqs: np.ndarray, cross: np.ndarray, power: np.ndarray, f0: float, f1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Complex impedance (MOhm) between ``f0`` and ``f1`` from smoothed spectra."""
    if not f0 < f1:
        raise ValueError(f"f0 ({f0}) must be less than f1 ({f1}).")
    mask = (freqs > f0) & (freqs < f1)
    if not mask.any():
        raise ValueError(
            f"No frequency bins between f0={f0} and f1={f1} Hz (frequency resolution "
            f"{freqs[1]:.4g} Hz, Nyquist {freqs[-1]:.4g} Hz)."
        )
    return freqs[mask], cross[mask] / power[mask] * 1000


def resonance(freqs: np.ndarray, z: np.ndarray) -> dict[str, float]:
    """Q, resonance frequency and peak of an impedance magnitude curve.

    Q is the peak divided by the impedance at the lowest frequency.
    """
    indx = np.argmax(z)
    return {
        "q": float(z[indx] / z[0]),
        "frequency_hz": float(freqs[indx]),
        "impedance_MOhm": float(z[indx]),
    }


@register_acq_config
@dataclass(frozen=True)
class ChirpAcquisitionConfig(BaseAcquisitionConfig):
    """Configuration class for chirp acquisition analysis.

    Attributes:
        chirp: The current played during the recording, in pA: a numpy array, or the
            path of the .atf file used in Clampex. One value per recorded sample, from
            the start of the sweep; if the recording is resampled, so is the chirp.
            With several columns (samples x sweeps) every sweep of a file uses its own
            column, and file types without sweeps use the acquisition number. A single
            column is used for every acquisition.
        f0: The lowest frequency to analyze. The impedance there is the reference for
            Q, so choose one that the chirp covers well: with 0 Hz the reference is
            mostly drift and noise. 0.5 Hz is a common choice. The chirp should start
            below it.
        f1: The highest frequency to analyze, not above the end of the chirp.
        smooth_hz: The impedance is averaged over neighboring frequencies with a Hann
            window of this total width. Without it (0) noise at single frequencies
            decides Q and the resonance frequency. A wide window lowers a sharp
            resonance: with 2 Hz a model neuron with a Q of 3.2 gives 3.0 to 3.1, and
            a narrow resonance (2.5 Hz wide at 5 Hz) with a Q of 2.0 gives 1.8.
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
    smooth_hz: float = 2.0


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
        self._spectra: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _load_chirp(
        self, chirp: np.ndarray | Path | str
    ) -> tuple[np.ndarray, float | None]:
        """Loads the chirp stimulus as a 2D array (samples x sweeps).

        Args:
            chirp: Array, or path to an .atf file (time column is dropped).

        Returns:
            tuple[np.ndarray, float | None]: 2D stimulus array and the sampling rate of
            the file (``None`` for an array). A 1D array is treated as a single chirp
            shared by every acquisition.
        """
        fs = None
        if isinstance(chirp, (Path, str)):
            path = Path(chirp).resolve()
            chirp, fs = _read_atf(path, path.stat().st_mtime_ns)
        chirp = np.asarray(chirp, dtype=float)
        if chirp.ndim == 1:
            chirp = chirp[:, None]
        return chirp, fs

    def _chirp_for_acq(self, chirp: np.ndarray) -> np.ndarray:
        """Selects the chirp column of this sweep."""
        if chirp.shape[1] == 1:
            return chirp[:, 0]
        # The acquisition number counts on over files, the sweep does not.
        if self.acq_data.sweep is not None:
            column = self.acq_data.sweep
            name = f"Sweep {column + 1} of acquisition {self.acq_data.acq_number}"
        else:
            column = self.acq_data.acq_number - 1
            name = f"Acquisition {self.acq_data.acq_number}"
        if not 0 <= column < chirp.shape[1]:
            raise ValueError(
                f"{name} has no matching chirp "
                f"column (chirp has {chirp.shape[1]} columns)."
            )
        return chirp[:, column]

    def _check_stimulus(self, chirp: np.ndarray, fs: float | None) -> None:
        """Warns when Clampex cannot have played the whole .atf file as intended.

        Clampex checks none of this. The messages do not name the acquisition, so
        that Python shows each of them once and not for every sweep.
        """
        recorded = self.acq_data._fs
        if fs is not None and abs(fs / recorded - 1) > 1e-3:
            warnings.warn(
                f"The chirp file is for {fs:.6g} Hz, but the recording has "
                f"{recorded:.6g} Hz. Clampex plays one value per sample, so the chirp "
                f"ran {recorded / fs:.3g} times as fast as intended.",
                UserWarning,
                stacklevel=3,
            )
        played = np.flatnonzero(chirp.any(axis=1))
        size = self.acq_data.array.size
        if played.size and played[-1] >= size:
            warnings.warn(
                f"The recording ({size} samples) is shorter than the chirp "
                f"({played[-1] + 1} samples), so the end of the chirp was not played.",
                UserWarning,
                stacklevel=3,
            )
        n_sweeps = self.acq_data.n_sweeps
        if n_sweeps is not None and n_sweeps < chirp.shape[1]:
            # Equal apart from the rounding of the file.
            same = np.ptp(chirp, axis=1).max() <= 1e-3 * np.abs(chirp).max()
            if not same:
                warnings.warn(
                    f"The recording has {n_sweeps} sweeps, but the chirp file has "
                    f"{chirp.shape[1]} columns. Every sweep plays the next column, so "
                    "the last ones were not played.",
                    UserWarning,
                    stacklevel=3,
                )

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
        self._spectra = None
        if isinstance(config.chirp, (Path, str)):
            self._check_stimulus(*self._load_chirp(config.chirp))
        for key, value in resonance(*self.z()).items():
            self[key] = value

    def spectra(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Smoothed spectra from 0 Hz to the Nyquist frequency.

        The means of the recording and the chirp are subtracted first. Otherwise the
        resting potential is a step where the recording ends, which has power at all
        frequencies.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Frequencies (Hz), the
            cross-spectrum of chirp and response (pA mV / Hz) and the power spectrum of
            the chirp (pA^2 / Hz).

        Raises:
            ValueError: If the config is not loaded or the chirp has no column for this
                acquisition.
        """
        if self.config is None:
            raise ValueError("Config not loaded. Analyze data first.")
        if self._spectra is not None:
            return self._spectra
        chirp = self._chirp_for_acq(self._load_chirp(self.config.chirp)[0])
        # Read first: it sets the sampling rate after resampling.
        acquisition = self.acq_data.acquisition
        fs = self.acq_data.fs
        ratio = fs / self.acq_data._fs
        if ratio != 1:
            times = np.arange(int(chirp.size * ratio)) / ratio
            chirp = np.interp(times, np.arange(chirp.size), chirp)
        size = min(acquisition.size, chirp.size)
        acquisition = acquisition[:size] - acquisition[:size].mean()
        chirp = chirp[:size] - chirp[:size].mean()

        fastest = fft.next_fast_len(size, real=True)
        c_fft = fft.rfft(chirp, n=fastest)
        a_fft = fft.rfft(acquisition, n=fastest)
        freqs = fft.rfftfreq(fastest, 1 / fs)
        cross = np.conj(c_fft) * a_fft / (fs * size)
        power = np.abs(c_fft) ** 2 / (fs * size)
        self._spectra = (
            freqs,
            smooth_spectrum(cross, freqs[1], self.config.smooth_hz),
            smooth_spectrum(power, freqs[1], self.config.smooth_hz),
        )
        return self._spectra

    def z_complex(self) -> tuple[np.ndarray, np.ndarray]:
        """Complex impedance: cross-spectrum over the power spectrum of the chirp.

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
        return impedance(*self.spectra(), self.config.f0, self.config.f1)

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
