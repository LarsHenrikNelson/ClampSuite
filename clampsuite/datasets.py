"""Example recordings from the GIN repository, used by the docs and the tests."""

import time
from collections.abc import Iterable
from http.client import HTTPException
from pathlib import Path
from urllib import request

GIN_URL = "https://gin.g-node.org/LarsHenrikNelson/ClampSuite/raw/master"


def _numbered(prefix: str, first: int, last: int, suffix: str = ".mat") -> list[str]:
    return [f"{prefix}{i}{suffix}" for i in range(first, last + 1)]


# Folder on GIN and file names of every set: recordings first, other files last.
_DATASETS: dict[str, tuple[str, list[str]]] = {
    "chirp": (
        "ABF/chirp",
        [
            "2026_06_24_0003.abf",
            "2026_06_24_0008.abf",
            "chirp_0hz_20hz_20s_25pa.atf",
        ],
    ),
    "interneuron_current_clamp": (
        "ScanImage/interneuron_current_clamp",
        _numbered("AD0_", 281, 332),
    ),
    "interneuron_mepsc": ("ScanImage/interneuron_mepsc", _numbered("AD0_", 1, 10)),
    "msn_current_clamp": ("ScanImage/msn_current_clamp", _numbered("AD0_", 1, 56)),
    "msn_epsc": (
        "CS_JSON/msn_epsc",
        [
            *_numbered("2024_03_07_2_AD0_", 44, 53, ".json"),
            "2024_03_07_2.yaml",
            "2024_03_07_2.xlsx",
        ],
    ),
    "msn_mepsc": ("ScanImage/msn_mepsc", _numbered("AD0_", 61, 70)),
    "msn_oepsc": ("ScanImage/msn_oepsc", _numbered("AD0_", 1, 10)),
    "msn_olfp": ("ScanImage/msn_olfp", _numbered("AD1_", 1, 10)),
    "paired_pulse": ("ScanImage/paired_pulse", _numbered("AD0_", 1, 10)),
    "spontaneous_spikes": (
        "ABF/spontaneous_spikes",
        [f"2026_07_23_{i:04}.abf" for i in (0, 1, 2, 14, 15, 16)],
    ),
}


def sample_data(name: str) -> list[Path]:
    """Download a set of example recordings and return the paths of its files.

    The files are kept in ``~/.clampsuite/<name>``, so each is downloaded only once.
    They come from the
    `ClampSuite repository on GIN <https://gin.g-node.org/LarsHenrikNelson/ClampSuite>`_.

    ============================= ====================================================
    Name                          Content
    ============================= ====================================================
    ``chirp``                     Current clamp with a chirp stimulus: 2 ``.abf`` files
                                  and the stimulus, an ``.atf`` file
    ``interneuron_current_clamp`` Current clamp of an interneuron: 52 ``.mat`` files
    ``interneuron_mepsc``         mEPSCs of an interneuron: 10 ``.mat`` files
    ``msn_current_clamp``         Current clamp (steps and ramps) of a medium spiny
                                  neuron: 56 ``.mat`` files
    ``msn_epsc``                  EPSCs saved by the old GUI: 10 ``.json`` files, their
                                  settings (``.yaml``) and results (``.xlsx``)
    ``msn_mepsc``                 mEPSCs of a medium spiny neuron: 10 ``.mat`` files
    ``msn_oepsc``                 Optically evoked EPSCs: 10 ``.mat`` files
    ``msn_olfp``                  Optically evoked field potentials: 10 ``.mat`` files
    ``paired_pulse``              Evoked PSCs with two pulses: 10 ``.mat`` files
    ``spontaneous_spikes``        Spikes in loose-patch recordings: 6 ``.abf`` files
    ============================= ====================================================

    Args:
        name: Name of the set.

    Returns:
        list[Path]: The files, recordings first.

    Raises:
        ValueError: If there is no set with this name.
        RuntimeError: If a file cannot be downloaded.
    """
    if name not in _DATASETS:
        raise ValueError(f"No sample data {name!r}, only {sorted(_DATASETS)}")
    folder, file_names = _DATASETS[name]
    return download_files(folder, file_names)


def download_files(folder: str, file_names: Iterable[str]) -> list[Path]:
    """Download files of one folder on GIN, unless they are already there.

    Args:
        folder: Folder in the repository, e.g. ``"ScanImage/msn_mepsc"``. Its last
            part is the name of the folder in ``~/.clampsuite``.
        file_names: Names of the files.

    Returns:
        list[Path]: The local files, in the order of ``file_names``.
    """
    destination = Path.home() / ".clampsuite" / folder.rsplit("/", 1)[-1]
    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / name for name in file_names]
    for path in paths:
        if not path.exists():
            _download(f"{GIN_URL}/{folder}/{path.name}", path)
    return paths


def _download(url: str, destination: Path, retries: int = 3, timeout: float = 30.0):
    """Download a file with a timeout and retries.

    GIN can be slow or drop connections. The file only gets its name when it is
    complete, so a partial download is never used.
    """
    part = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with request.urlopen(url, timeout=timeout) as response:
                part.write_bytes(response.read())
            part.replace(destination)
            return
        # HTTPException: the connection was closed too early.
        except (OSError, HTTPException) as err:
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(
                    f"Could not download {url} after {retries} attempts"
                ) from err
            time.sleep(2 * attempt)
