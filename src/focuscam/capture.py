"""Read frames from a webcam or a recorded video at a fixed sample rate."""

from __future__ import annotations

import time
from collections.abc import Iterator

import cv2
import numpy as np

DEFAULT_SAMPLE_FPS = 5.0


def iter_video_frames(path: str, sample_fps: float = DEFAULT_SAMPLE_FPS) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, BGR frame) from a video file, subsampled to ``sample_fps``.

    Timestamps come from the video's own frame rate, so results do not depend on
    how fast the machine can decode.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = 1.0 / sample_fps
    next_t = 0.0
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / native_fps
            index += 1
            if t + 1e-9 < next_t:
                continue
            next_t += step
            yield t, frame
    finally:
        cap.release()


def iter_webcam_frames(
    camera_index: int = 0, sample_fps: float = DEFAULT_SAMPLE_FPS
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds_since_start, BGR frame) from a live webcam at roughly ``sample_fps``."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")
    step = 1.0 / sample_fps
    start = time.monotonic()
    next_t = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - start
            if t < next_t:
                continue
            next_t = t + step
            yield t, frame
    finally:
        cap.release()
