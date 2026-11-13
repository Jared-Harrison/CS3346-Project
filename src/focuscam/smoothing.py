"""Temporal smoothing of per-second attending/away predictions."""

from __future__ import annotations

import numpy as np


def moving_window_vote(is_away: np.ndarray, window: int = 5) -> np.ndarray:
    """Majority vote over a centred window of ``window`` seconds.

    ``is_away`` is a boolean array with one entry per second. Ties count as away.
    A window of 1 returns the input unchanged.
    """
    is_away = np.asarray(is_away, dtype=bool)
    if window <= 1 or is_away.size == 0:
        return is_away.copy()
    kernel = np.ones(window)
    counts = np.convolve(is_away.astype(float), kernel, mode="same")
    sizes = np.convolve(np.ones(is_away.size), kernel, mode="same")
    return counts * 2 >= sizes
