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
) -> Path:
    """Writes a numpy array to an .atf file.

    Args:
        data: 1D (one signal) or 2D where cols are signals and rows are samples.
            Written after a time column, with zero padding at the end to a
            multiple of 64 samples, at 10 significant digits. A 2D array with
            more columns than rows is written as given but warns, since it is
            most likely transposed.
        fs: Sample rate of the data.
        path: File to write. ``.atf`` is appended when the name does not already
            end in it (``stim`` -> ``stim.atf``, ``stim.txt`` -> ``stim.txt.atf``).
            Missing parent directories are created; an existing file is
            overwritten.

    Returns:
        Path: The file written.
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

    # 2. Pad trailing edge to the nearest multiple of 64 (Digidata DMA buffer block)
    remainder = n_samples % 64
    if remainder != 0:
        pad_size = 64 - remainder
        padding = np.zeros((pad_size, n_channels))
        output_data = np.vstack((data, padding))
    else:
        output_data = data

    # 3. Construct time vector column matching exact sampling rate
    time = np.arange(output_data.shape[0]) / fs
    output = np.hstack((time.reshape(-1, 1), output_data))

    target_path = Path(path)
    if target_path.suffix.lower() != ".atf":
        target_path = target_path.with_name(target_path.name + ".atf")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # 5. Write ATF file
    header = _atf_header(output)
    with open(target_path, "w") as wr:
        wr.write(header)
        # 10 significant digits: time stamps stay distinct for long recordings
        # (6 digits repeated them past 10 s at 20 kHz).
        np.savetxt(wr, output, delimiter="\t", fmt="%.9e")
    return target_path
