import math
import warnings
from pathlib import Path

import numpy as np


def _atf_header(array: np.ndarray) -> str:
    """ATF 1.0 header for ``array`` (time column included): no optional
    records, the column count, and one empty title per column."""
    cols = array.shape[1]
    titles = "\t".join(['""'] * cols)
    return f"ATF\t1.0\n0\t{cols}\n{titles}\n"


def write_atf(
    data: np.ndarray,
    fs: float,
    path: str | Path,
    sweep_samples: int | None = None,
) -> Path:
    """Writes a stimulus to an .atf file for Clampex.

    Clampex keeps the first and the last 1/64 of a sweep at the holding level and
    skips the part of the stimulus that falls there. After the end of a stimulus file
    its last value stays on. The data is therefore padded with zeros at both ends:
    it starts at sample ``ceil(sweep_samples / 64)`` and ends before the last 1/64.
    The file has as many samples as the sweep.

    Set the sweep in Clampex to the length of the file and to the same sampling
    rate. Clampex checks neither. For a longer sweep pass its length as
    ``sweep_samples``, because it needs more zeros at the start.

    Args:
        data: 1D (one signal) or 2D where cols are signals and rows are samples.
            Every sweep plays the next column. Written after a time column, at 10
            significant digits. A 2D array with more columns than rows is written
            as given but warns, since it is most likely transposed.
        fs: Sample rate of the data.
        path: File to write. ``.atf`` is appended when the name does not already
            end in it (``stim`` -> ``stim.atf``, ``stim.txt`` -> ``stim.txt.atf``).
            Missing parent directories are created; an existing file is
            overwritten.
        sweep_samples: Length of the sweep in Clampex, in samples. ``None`` uses
            the shortest multiple of 64 that fits the data:
            ``64 * ceil(len(data) / 62)``.

    Returns:
        Path: The file written.

    Raises:
        ValueError: If the data does not fit into ``sweep_samples``.
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n_samples, n_channels = data.shape
    if n_channels > n_samples:
        warnings.warn(
            f"data has {n_channels} columns (signals) but only {n_samples} rows "
            "(samples); it may be transposed (expected samples x signals).",
            UserWarning,
            stacklevel=2,
        )

    shortest = 64 * math.ceil(n_samples / 62)
    if sweep_samples is None:
        sweep_samples = shortest
    hold = math.ceil(sweep_samples / 64)
    if n_samples > sweep_samples - 2 * hold:
        raise ValueError(
            f"{n_samples} samples do not fit into a sweep of {sweep_samples} samples: "
            f"Clampex holds the first and last 1/64. Use {shortest} samples or more."
        )
    output = np.zeros((sweep_samples, n_channels + 1))
    output[:, 0] = np.arange(sweep_samples) / fs
    output[hold : hold + n_samples, 1:] = data

    target_path = Path(path)
    if target_path.suffix.lower() != ".atf":
        target_path = target_path.with_name(target_path.name + ".atf")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    header = _atf_header(output)
    with open(target_path, "w") as wr:
        wr.write(header)
        # 10 significant digits: time stamps stay distinct for long recordings
        # (6 digits repeated them past 10 s at 20 kHz).
        np.savetxt(wr, output, delimiter="\t", fmt="%.9e")
    return target_path
