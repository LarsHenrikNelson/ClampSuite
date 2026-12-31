"""Download test acquisitions from the GIN data repository.

This module is test-only infrastructure and is not part of the installed
``clampsuite`` package. Files are cached under ``~/.clampsuite/<acq_type>``
so that repeated test runs and CI jobs download each file only once.
"""

import time
from pathlib import Path
from typing import Literal
from urllib import request

SCANIMAGE_DATA_URL = (
    "https://gin.g-node.org/LarsHenrikNelson/ClampSuite/raw/master/ScanImage"
)
CSJSON_DATA_URL = (
    "https://gin.g-node.org/LarsHenrikNelson/ClampSuite/raw/master/CS_JSON"
)
ABF_DATA_URL = "https://gin.g-node.org/LarsHenrikNelson/ClampSuite/raw/master/ABF"
URLS = {
    "interneuron_current_clamp": ([281, 332], "AD0_"),
    "msn_current_clamp": ([1, 56], "AD0_"),
    "msn_mepsc": ([61, 70], "AD0_"),
    # CS_JSON only: the first 10 acquisitions of experiment 2024_03_07_2
    # (its YAML and xlsx cover AD0_31-60; see MSN_EPSC_EXTRA_FILES).
    "msn_epsc": ([44, 53], "2024_03_07_2_AD0_"),
    "msn_olfp": ([1, 10], "AD1_"),
    "msn_oepsc": ([1, 10], "AD0_"),
    "interneuron_mepsc": ([1, 10], "AD0_"),
    "paired_pulse": ([1, 10], "AD0_"),
}
# Unnumbered files that sit next to the msn_epsc JSONs on GIN.
MSN_EPSC_EXTRA_FILES = ["2024_03_07_2.yaml", "2024_03_07_2.xlsx"]
# Results of the old analysis (0.0.5) of all 56 msn_current_clamp recordings.
MSN_CURRENT_CLAMP_EXTRA_FILES = ["msn_current_clamp.xlsx"]

# Two recordings of 3 sweeps and the stimulus file that was played.
CHIRP_FILES = [
    "2026_06_24_0003.abf",
    "2026_06_24_0008.abf",
    "chirp_0hz_20hz_20s_25pa.atf",
]


def download_url(url: str, destination: Path, retries: int = 3, timeout: float = 30.0):
    """Download url to destination with a timeout and retries.

    GIN can be slow or drop connections, so failed or partial downloads are
    removed and retried instead of being left in the cache as corrupt files.
    """
    error = None
    for attempt in range(1, retries + 1):
        temp_file = destination.with_suffix(destination.suffix + ".part")
        try:
            with (
                request.urlopen(url, timeout=timeout) as response,
                temp_file.open("wb") as wf,
            ):
                wf.write(response.read())
            temp_file.replace(destination)
            return
        except OSError as err:
            error = err
            if temp_file.exists():
                temp_file.unlink()
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url} after {retries} attempts") from error


def download_test_acquisitions(
    parent_url: str,
    acq_type: str,
    acq_prefix: str,
    acqs: list[int],
    cache_path: str | Path | None = None,
    filetype: Literal["json", "mat"] = "mat",
) -> list[Path]:
    """Download acquisitions acqs[0] through acqs[1] into the cache.

    GIN hosts one file per acquisition, named ``<acq_prefix><number>.<filetype>``
    under ``<parent_url>/<acq_type>``. The returned list contains the cached
    path of every file, downloading each file that is not cached yet.
    """
    if cache_path is None:
        cache_path = Path.home() / ".clampsuite" / acq_type
    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(acqs[0], acqs[1] + 1):
        url = f"{parent_url}/{acq_type}/{acq_prefix}{i}.{filetype}"
        destination = cache_path / f"{acq_prefix}{i}.{filetype}"
        files.append(destination)
        if not destination.exists():
            download_url(url, destination)
    return files


def download_extra_files(
    parent_url: str,
    acq_type: str,
    file_names: list[str],
    cache_path: str | Path | None = None,
) -> list[Path]:
    """Download unnumbered files (e.g. an experiment's YAML) into the cache."""
    if cache_path is None:
        cache_path = Path.home() / ".clampsuite" / acq_type
    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    files = []
    for name in file_names:
        destination = cache_path / name
        files.append(destination)
        if not destination.exists():
            download_url(f"{parent_url}/{acq_type}/{name}", destination)
    return files
