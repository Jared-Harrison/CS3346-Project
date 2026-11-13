"""Face-mesh features (head pose yaw/pitch, eye-gaze ratios) for the attention classifier.

Owner: Alex. Output must follow the prediction format in docs/data_format.md so
eval/run_eval.py can score it alongside the baseline.
"""

from __future__ import annotations

import numpy as np


def extract_features(frame_bgr: np.ndarray) -> dict[str, float] | None:
    """Return {"yaw", "pitch", "gaze_x", "gaze_y"} for the main face, or None if no face."""
    raise NotImplementedError
