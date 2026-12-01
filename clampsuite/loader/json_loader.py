import json
from collections.abc import Callable, Sequence
from math import nan
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from .base_loader import BaseLoader


class NumpyEncoder(json.JSONEncoder):
    """
    Special json encoder for numpy types. Numpy types are not accepted by the
    json encoder and need to be converted to python types.
    """

    def default(self, o: Any) -> Any:
        if isinstance(
            o,
            (
                np.intc,
                np.intp,
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
            ),
        ):
            return int(o)
        elif isinstance(o, (np.float16, np.float32, np.float64)):
            return float(o)
        elif isinstance(o, (np.ndarray,)):
            return o.tolist()
        elif isinstance(o, (PurePath, PurePosixPath, PureWindowsPath)):
            return str(o)
        return super().default(o)


class NumpyDecoder(json.JSONDecoder):
    """
    Special json encoder for numpy types. Numpy types are not accepted by the
    json encoder and need to be converted to python types.
    """

    def default(self, o):
        if isinstance(o, int):
            return np.int64(o)
        elif o is nan:
            return np.nan
        elif isinstance(o, float):
            return np.float64(o)
        elif isinstance(o, list):
            return np.array(o)
        elif isinstance(o, (PurePath, PurePosixPath, PureWindowsPath)):
            return str(o)


def load_json_file_legacy(path: PurePath | str) -> dict:
    """
    This function loads a json file and sets each key: value pair
    as an attribute of the an obj. The function has to catch a lot
    things that I have changed over the course of the program so
    that all of our saved files can be loaded.
    """
    with open(path) as rf:
        data = json.load(rf, cls=NumpyDecoder)
    if data["analysis"] == "oepsc":
        if not data.get("find_ct"):
            data["find_ct"] = False
        if not data.get("find_est_deay"):
            data["find_est_deay"] = False
        if not data.get("find_ct"):
            data["curve_fit_decay"] = False
    altered_keys = {"fv_x", "fp_x", "pulse_start", "slope", "slope_x"}
    for key in data:
        if key in altered_keys:
            new_key = "_" + key
            data[new_key] = data.pop(key)
        if key == "peak_x":
            new_key = "_" + key
            data[key] = data[key] * 10
            data[new_key] = data.pop(key)
        if isinstance(data[key], list):
            if key not in ["postsynaptic_events", "final_events"]:
                data[key] = np.array(data[key])
    if "pulse_amp" in data:
        data["pulse_amp"] = float(data["pulse_amp"])
    if "sample_rate_correction" in data and data["sample_rate_correction"] is not None:
        data["s_r_c"] = data.get("sample_rate_correction")
    return data


class JSONLoader(BaseLoader):
    def __init__(self, callback_func: Callable):
        super().__init__(callback_func)

    def load_json_file(self, path: PurePath | str) -> dict:
        """
        This function loads a json file and sets each key: value pair
        as an attribute of the an obj. The function has to catch a lot
        things that I have changed over the course of the program so
        that all of our saved files can be loaded.
        """
        with open(path) as rf:
            data = json.load(rf, cls=NumpyDecoder)
        if data["analysis"] == "oepsc":
            if not data.get("find_ct"):
                data["find_ct"] = False
            if not data.get("find_est_deay"):
                data["find_est_deay"] = False
            if not data.get("find_ct"):
                data["curve_fit_decay"] = False
        for key in data.keys():
            if isinstance(data[key], list):
                if key not in ["postsynaptic_events", "final_events"]:
                    data[key] = np.array(data[key])
        return data

    # JSON files round-trip raw parameter dicts, not AcquisitionData
    # objects; revisited with the C8i json_loader round-trip tests.
    def load_files(  # ty: ignore[incompatible-method-override]
        self, file_paths: Sequence[Path | str]
    ) -> dict[int, dict]:
        nacqs = len(file_paths)
        acquisitions: dict[int, dict] = {}
        for count, i in enumerate(file_paths):
            data = self.load_json_file(i)
            acquisitions[int(data["acq_number"])] = data
            self.callback_func(f"Loaded {count + 1} of {nacqs}")
        return acquisitions
