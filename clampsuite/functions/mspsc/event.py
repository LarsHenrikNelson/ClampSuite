from operator import index as as_index
from typing import Literal

import numpy as np

from ...functions.curve_fit import DExpDecay, DExpDecayFit, SExpDecay, estimate_decay
from ...functions.general import regress_subset
from .event_baseline import BaselineMethods, find_event_baseline
from .event_peak import find_peak


class PostsynapticEvent:
    """
    This class is a base Mini class that contains all the functions
    needed to analyze a mini event.
    """

    def __getitem__(self, index):
        return self._analysis_variables[index]

    def __setitem__(self, index, value):
        if index in self._analysis_variables:
            self._analysis_variables[index] = value
        else:
            raise ValueError("Index not in PostsynapticEvent.")

    def __init__(
        self,
        array: np.ndarray,
        fs: float,
        start_index: int,
        event_length: float,
        invert: bool = False,
        baseline_method: BaselineMethods = "climb",
    ):
        self.array = array
        self.baseline_method = baseline_method
        self.event_length = event_length
        self.s_r_c = fs / 1000
        self.fs = fs
        self._invert = invert

        self._analysis_variables: dict[str, float] = {}
        self._analysis_variables["peak_index"] = -1
        self._analysis_variables["baseline_index"] = -1
        self._analysis_variables["start_index"] = start_index
        self._analysis_variables["end_index"] = start_index + int(
            event_length * self.s_r_c
        )
        self._analysis_variables["rise_rate_10_90"] = np.nan
        self._analysis_variables["est_tau_index"] = -1
        self._analysis_variables["est_tau_y"] = np.nan
        self._decay_fit = None
        self._fit_type: Literal[0, 1, 2] = 0
        self._fit_end: int | None = None

    def _invert_sign(self):
        if self._invert:
            return -1
        else:
            return 1

    def get_variable(self, variable: str) -> None | float:
        return self._analysis_variables[variable]

    def _event_array(self) -> np.ndarray:
        y = self.array[
            self._analysis_variables["start_index"] : self._analysis_variables[
                "end_index"
            ]
        ]
        return y

    def find_peak(self):
        # Ignore the first 1 ms of the window, but never more than 10 samples:
        # above 10 kHz the window can start less than 1 ms before a real peak.
        peak = find_peak(
            self._event_array() * self._invert_sign(),
            self.fs,
            adjust_pos=min(10, round(self.s_r_c)),
        )
        if peak > -1:
            self["peak_index"] = int(peak + int(self["start_index"]))

    def find_baseline(self):
        peak = self["peak_index"] - self["start_index"]
        baseline = find_event_baseline(
            self._event_array() * self._invert_sign(),
            int(peak),
            self.fs,
            self.baseline_method,
        )
        self["baseline_index"] = int(baseline + self["start_index"])

    def estimate_decay(self):
        """Estimate the decay tau from the raw data frame.

        ``curve_fit.estimate_decay`` internally flips positive-going
        events, so its y value comes back in the negated frame; mirror it
        back into the raw data frame for positive-going events.
        """
        event_array = self.array[self["peak_index"] : self["end_index"]]
        baseline = self.array[self["baseline_index"]]
        event_array = event_array - baseline
        est_tau_y, est_tau_index = estimate_decay(event_array)
        if self.array[self["peak_index"]] > baseline:
            est_tau_y = -est_tau_y
        self["est_tau_y"] = est_tau_y + baseline
        self["est_tau_index"] = est_tau_index + self["peak_index"]

    def update(
        self, peak_index: int | None = None, baseline_index: int | None = None
    ) -> None:
        """Move the peak and/or the baseline and measure the event again.

        The decay is estimated again and refitted with the last fit type; every
        other measurement is derived from the two indices.

        Args:
            peak_index: New peak, a sample index of the trace. Must lie inside
                the event window. ``None`` keeps the current peak.
            baseline_index: New baseline, a sample index of the trace. Must come
                before the peak; it may lie before the event window. ``None``
                keeps the current baseline.

        Raises:
            ValueError: If the indices are not valid. The event is unchanged.
        """
        peak = as_index(self["peak_index"] if peak_index is None else peak_index)
        baseline = as_index(
            self["baseline_index"] if baseline_index is None else baseline_index
        )
        start, end = self["start_index"], self["end_index"]
        if not start <= peak < end:
            raise ValueError(
                f"Peak {peak} is outside the event window ({start} to {end - 1})"
            )
        if baseline < 0:
            raise ValueError(f"Baseline {baseline} is before the start of the trace")
        if baseline >= peak:
            raise ValueError(f"Baseline {baseline} must come before the peak {peak}")
        self["peak_index"] = peak
        self["baseline_index"] = baseline
        self.estimate_decay()
        self.curve_fit_decay(self._fit_type, self._fit_end)

    def curve_fit_decay(self, curve_fit_type: Literal[0, 1, 2], end_index: int | None):
        self._fit_type = curve_fit_type
        self._fit_end = end_index
        peak = self["peak_index"]
        est_tau = self.est_tau()
        if np.isnan(est_tau):
            if end_index is not None:
                end_index = min(self["end_index"], end_index)
            else:
                end_index = self["end_index"]
        elif end_index is not None:
            # est_tau is peak-anchored, so the 5 tau window starts at the
            # peak.
            event_end = int((est_tau * 5) * self.s_r_c) + self["peak_index"]
            end_index = min(event_end, end_index)
        else:
            event_end = int((est_tau * 5) * self.s_r_c) + self["peak_index"]
            end_index = min(self["end_index"], event_end)

        y = self.array[peak:end_index]
        x = np.arange(y.size) / self.s_r_c
        if curve_fit_type > 0:
            if curve_fit_type == 1:
                self._decay_fit = SExpDecay()
            else:
                self._decay_fit = DExpDecay()
            self._decay_fit.fit(x, y)
        else:
            self._decay_fit = None

    def decay(self) -> tuple[np.ndarray, np.ndarray]:
        if self._decay_fit is not None:
            fit_object = self._decay_fit
            params = fit_object.params
            # DExpDecayFit has no `tau` field; the extent follows the
            # slow component.
            if isinstance(params, DExpDecayFit):
                tau = params.tau_slow
            else:
                tau = params.tau
            end = tau * 5
            x = np.linspace(0, end, endpoint=False)
            y = fit_object.predict(x)
        else:
            x = np.array([])
            y = np.array([])
        return x, y

    def analyze(self):
        self.find_peak()
        if self["peak_index"] > 0:
            self.find_baseline()
            self.estimate_decay()

    def amplitude(self) -> float:
        return np.abs(
            self.array[self["peak_index"]] - self.array[self["baseline_index"]]
        )

    def peak(self) -> tuple[float, float]:
        return self["peak_index"] / self.s_r_c, self.array[self["peak_index"]]

    def baseline(self) -> tuple[float, float]:
        return self["baseline_index"] / self.s_r_c, self.array[self["baseline_index"]]

    def decay_fit(self) -> tuple[np.ndarray, np.ndarray]:
        if self._decay_fit is None:
            return np.array([]), np.array([])
        else:
            x = np.arange(self["peak_index"], self["end_index"]) / self.s_r_c
            y = self._decay_fit.predict(x - x[0])
            return x, y

    def rise_time(
        self,
        output_type: Literal["ms", "samples"] = "ms",
    ) -> float:
        if output_type == "ms":
            return (self["peak_index"] - self["baseline_index"]) / (self.fs / 1000)
        else:
            return self["peak_index"] - self["baseline_index"]

    def rise_rate_regress(
        self,
        start: float = 0.1,
        stop: float = 0.9,
        output_type: Literal["ms", "samples"] = "ms",
    ):
        slope = regress_subset(
            self.array[self["baseline_index"] : self["peak_index"]], start, stop
        )
        # The rate is a magnitude; the slope of a negative-going event is
        # negative. (The abs used to be applied to the samples branch
        # only, so the default ms output was signed.)
        if output_type == "ms":
            return np.abs(slope) * (self.fs / 1000)
        else:
            return np.abs(slope)

    def est_tau(
        self,
        output_type: Literal["ms", "samples"] = "ms",
    ) -> float:
        """The decay tau estimated from the peak.

        Measured from the peak to the 1/e crossing of the decay, matching
        the original package's ``final_tau_x``; the rise time is excluded
        so ``check_event`` can compare decay against rise and against
        ``min_decay_time``.
        """
        if output_type == "ms":
            return (self["est_tau_index"] - self["peak_index"]) / (self.fs / 1000)
        else:
            return self["est_tau_index"] - self["peak_index"]

    def rise_rate(self, output_type: Literal["ms", "samples"] = "ms"):
        return self.amplitude() / self.rise_time(output_type=output_type)

    def data(
        self,
        output_type: Literal["ms", "samples"] = "ms",
    ) -> dict:
        output = {}
        output["est_tau_ms"] = self.est_tau(output_type=output_type)
        output["rise_time_ms"] = self.rise_time(output_type=output_type)
        output["rise_rate_pa/ms_regress"] = self.rise_rate_regress(
            output_type=output_type
        )
        output["amplitude_pa"] = self.amplitude()
        output["rise_rate_pa/ms"] = self.rise_rate()
        output["peak_ms"] = self._analysis_variables["peak_index"] / (self.fs / 1000)
        if self._decay_fit:
            fit_values = self._decay_fit.params._asdict()
            output.update({f"fit_{key}": value for key, value in fit_values.items()})
        return output

    def event(self) -> tuple[np.ndarray, np.ndarray]:
        y = self._event_array()
        x = np.arange(
            self._analysis_variables["start_index"],
            self._analysis_variables["end_index"],
        ) / (self.fs / 1000)
        return x, y
