"""Mixin functions for evoked LFP acquisition analysis.

These functions are the computational core for a not-yet-implemented LFP
analysis class (owner note, C8d: they were stripped from the old class,
which is why they take ``self``).  They expect a host object providing
``filtered_array`` (the filtered LFP trace), ``_pulse_start`` (pulse
onset in samples) and ``s_r_c`` (samples per millisecond), and they
populate ``fp_y``/``_fp_x`` (field potential), ``fv_y``/``_fv_x`` (fiber
volley) and ``max_x``/``max_y`` plus ``slope_y``/``_slope_x`` (field
potential onset slope).

The expected signal shape is a bimodal optogenetic-stimulus response: a
low-amplitude fiber volley followed by a much larger field-response
deflection, both negative-going in the filtered trace.  Positive-going
responses produce the ``np.nan`` not-found sentinel instead of values.
"""

import numpy as np
from scipy import signal


def field_potential(self) -> None:
    """
    Find the field potential as the largest negative deflection within
    the window from 4.4 ms to 20 ms after the pulse start.

    The window is expected to contain the bimodal response: the fiber
    volley (low amplitude) and the field response (much larger), both
    negative-going, so the field potential is the window minimum.  If
    the window is not negative-going (``abs(max) >= abs(min)``, e.g. a
    positive-going response or a window dominated by the zero baseline),
    ``fp_y`` and ``_fp_x`` are set to ``np.nan``.

    Returns
    -------
    None.

    """
    # The end value was chosed based on experimental data.
    w_end = self._pulse_start + int(20 * self.s_r_c)

    # The start value was chosen based on experimental data.
    w_start = self._pulse_start + int(4.4 * self.s_r_c)

    if abs(np.max(self.filtered_array[w_start:w_end])) < abs(
        np.min(self.filtered_array[w_start:w_end])
    ):
        self.fp_y = np.min(self.filtered_array[w_start:w_end])
        self._fp_x = np.argmin(self.filtered_array[w_start:w_end]) + w_start
    else:
        self.fp_y = np.nan
        self._fp_x = np.nan


def find_fiber_volley(self) -> None:
    """
    Find the fiber volley as the first negative deflection between the
    pulse start and the field potential.

    The volley is located with ``scipy.signal.find_peaks`` on the
    negated trace (minimum half-width 0.5 ms); if no peak is found, the
    windowed minimum from :func:`fiber_volley_sec` is used instead.  A
    missing field potential (``None`` or NaN ``_fp_x``) propagates:
    ``fv_y`` and ``_fv_x`` are set to ``np.nan``.

    Returns
    -------
    None.

    """
    if self._fp_x is None or np.isnan(self._fp_x):
        self.fv_y = np.nan
        self._fv_x = np.nan
    else:
        peaks, _ = signal.find_peaks(
            -1 * self.filtered_array[self._pulse_start : self._fp_x],
            width=int(0.5 * self.s_r_c),
        )
        if len(peaks) > 0:
            self._fv_x = int(peaks[0] + self._pulse_start)
            self.fv_y = self.filtered_array[self._fv_x]
        else:
            self.fv_y, self._fv_x = self.fiber_volley_sec()


def fiber_volley_sec(self) -> tuple[float, float | int]:
    """
    Find the fiber volley as the windowed minimum before the field
    potential.

    The search window starts 0.9 ms after the pulse start.  It ends
    2 ms before the field potential when the field potential occurs
    within 7.4 ms of the pulse start, otherwise 4 ms before it, capped
    at 49 ms after the pulse start.

    Returns
    -------
    tuple[float, float | int]
        ``(fv_y, fv_x)`` with ``fv_x`` an absolute sample index.  When
        the field potential sits so close to the pulse start that the
        window is empty, both values are ``np.nan``.

    """
    w_start = self._pulse_start + int(0.9 * self.s_r_c)
    if self._fp_x < (self._pulse_start + int(7.4 * self.s_r_c)):
        w_end = self._fp_x - int(2 * self.s_r_c)
    else:
        w_end = self._fp_x - int(4 * self.s_r_c)
        if w_end > (self._pulse_start + int(49 * self.s_r_c)):
            w_end = self._pulse_start + int(49 * self.s_r_c)
    if w_end <= w_start:
        return np.nan, np.nan
    fv_y = np.min(self.filtered_array[w_start:w_end])
    fv_x = np.argmin(self.filtered_array[w_start:w_end]) + w_start
    return fv_y, int(fv_x)


def find_slope_array_sec(self, w_end: int | float | None) -> None:
    """
    Compute the field-potential onset slope arrays relative to the fiber
    volley window.

    The volley window starts at ``w_start`` (the minimum of the trace
    from 0.9 ms after the pulse start to ``x``, where ``x`` sits 1.9 ms
    (field potential within 7.4 ms of the pulse start) or 3.9 ms (and
    capped at 4.9 ms) before ``w_end``).  ``max_x``/``max_y`` become the
    largest positive deflection between ``w_start`` and ``w_end`` and
    ``slope_y``/``_slope_x`` the middle 10-90 % of the trace from
    ``max_x`` to ``w_end``; the two arrays stay aligned
    sample-for-sample.

    A ``w_end`` that is ``None`` or NaN, or a volley window that would be
    empty, produces the NaN sentinel row ``[np.nan]`` for both slope
    arrays and NaN ``max_x``/``max_y``.

    Returns
    -------
    None.

    """
    start = self._pulse_start
    x_values = np.arange(self.filtered_array.size)
    if w_end is not None and not np.isnan(w_end):
        w_end = int(w_end)
        if w_end < (start + int(7.4 * self.s_r_c)):
            x = w_end - int(1.9 * self.s_r_c)
        else:
            x = w_end - int(3.9 * self.s_r_c)
            if x > (start + int(4.9 * self.s_r_c)):
                x = start + int(4.9 * self.s_r_c)
        if x <= (start + int(0.9 * self.s_r_c)):
            # The volley window would be empty; report the not-found
            # sentinel instead of crashing on the argmin below.
            self.max_x = np.nan
            self.max_y = np.nan
            self.slope_y = [np.nan]
            self._slope_x = [np.nan]
            return
        w_start = np.argmin(
            self.filtered_array[(start + int(0.9 * self.s_r_c)) : x]
        ) + (start + int(0.9 * self.s_r_c))
        self.max_x = np.argmax(self.filtered_array[w_start:w_end]) + w_start
        self.max_y = np.max(self.filtered_array[w_start:w_end])
        y_array_subset = self.filtered_array[self.max_x : w_end]
        x_array_subset = x_values[self.max_x : w_end]
        self.slope_y = y_array_subset[
            int(len(y_array_subset) * 0.1) : int(len(y_array_subset) * 0.9)
        ]
        self._slope_x = x_array_subset[
            int(len(x_array_subset) * 0.1) : int(len(x_array_subset) * 0.9)
        ]
    else:
        self.max_x = np.nan
        self.max_y = np.nan
        self.slope_y = [np.nan]
        self._slope_x = [np.nan]


def find_slope_start(self):
    """
    Find the start of the field-potential onset slope as the largest
    positive deflection between the fiber volley and the field
    potential.

    The search runs ``scipy.signal.find_peaks`` (minimum half-width
    0.5 ms) on the trace between ``_fv_x`` and ``_fp_x`` and takes the
    tallest peak; with no peak the search falls back to 1 ms after the
    fiber volley.  Sets ``max_x``/``max_y``.

    Returns
    -------
    None.

    """
    peaks, _ = signal.find_peaks(
        self.filtered_array[self._fv_x : self._fp_x], width=int(0.5 * self.s_r_c)
    )
    if len(peaks) > 0:
        indices = peaks + self._fv_x
        temp = np.argmax(self.filtered_array[indices])
        self.max_x = indices[temp]
    else:
        self.max_x = self._fv_x + int(1 * self.s_r_c)
    self.max_y = self.filtered_array[self.max_x]


def find_slope_array(self) -> None:
    """
    Compute the field-potential onset slope arrays from ``max_x`` (the
    slope start) to the field potential.

    ``slope_y``/``_slope_x`` become the middle 10-90 % of the trace from
    ``max_x`` to ``_fp_x`` (inclusive); the two arrays stay aligned
    sample-for-sample.

    Returns
    -------
    None.

    """
    x_array_subset = np.arange(self.max_x, self._fp_x + 1)
    y_array_subset = self.filtered_array[self.max_x : self._fp_x + 1]
    self.slope_y = y_array_subset[
        int(len(y_array_subset) * 0.1) : int(len(y_array_subset) * 0.9)
    ]
    self._slope_x = x_array_subset[
        int(len(x_array_subset) * 0.1) : int(len(x_array_subset) * 0.9)
    ]
