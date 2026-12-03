import numpy as np

VELOCITY_KEYS = [
    "min_velocity_index",
    "min_velocity_mv/ms",
    "max_velocity_index",
    "max_velocity_mv/ms",
]


def spk_velocity(
    dv: np.ndarray, start: int, end: int, fs: float
) -> tuple[int, float, int, float]:
    min_pos = int(np.argmin(dv[start:end]) + start)
    min_val = dv[min_pos] * (fs / 1000)
    max_pos = int(np.argmax(dv[start:end]) + start)
    max_val = dv[max_pos] * (fs / 1000)
    return min_pos, min_val, max_pos, max_val
