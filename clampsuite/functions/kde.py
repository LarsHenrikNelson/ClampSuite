import numpy as np
from KDEpy import FFTKDE


def create_kde(df, column):
    """Kernel-density estimate for one column of a results table.

    The grid is a power-of-two-length linspace spanning the data plus a
    1 % covariance margin.  Non-``"Rise time (ms)"`` columns use the ISJ
    bandwidth, that column uses Silverman's.  Degenerate data (fewer
    than three distinct values breaks ISJ/Silverman bandwidth selection
    and evaluation on the data-derived grid) falls back to KDEpy's
    default bandwidth on KDEpy's own grid.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(density, grid)`` with equal
        lengths.
    """
    y = df[column].dropna().to_numpy()
    if y.size == 0:
        raise ValueError(f"Column {column!r} has no data")
    bw = np.cov(y)
    min_y = y.min() - bw * 0.01
    max_y = y.max() + bw * 0.01
    power2 = int(np.ceil(np.log2(y.size)))
    x = np.linspace(min_y, max_y, num=2**power2)
    try:
        if column != "Rise time (ms)":
            y_kde = FFTKDE(bw="ISJ", kernel="gaussian").fit(y).evaluate(x)
        else:
            y_kde = FFTKDE(bw="silverman", kernel="gaussian").fit(y).evaluate(x)
    except ValueError:
        # KDEpy's evaluate() without arguments returns (grid, density);
        # unpack it so the returned pair stays length-consistent.
        x, y_kde = FFTKDE(kernel="gaussian").fit(y).evaluate()
    return y_kde, x
