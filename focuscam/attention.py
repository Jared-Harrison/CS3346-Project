from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable


class Label(str, Enum):
    ATTENDING = "attending"
    AWAY = "away"


@dataclass(frozen=True)
class AttentionResult:
    label: Label
    # Model confidence in ``label`` (0..1). Informational only.
    confidence: float = 1.0
    # Whether a face was found at all, if the detector knows. Informational.
    face_detected: Optional[bool] = None


@runtime_checkable
class AttentionDetector(Protocol):
    def predict(self, frame: Any) -> AttentionResult: ...


# ---------------------------------------------------------------------------
# Built-in detectors
# ---------------------------------------------------------------------------


class FacePresenceDetector:
    """Baseline from the proposal: "attending" whenever a frontal face is visible.

    Uses OpenCV's bundled Haar cascade, so it needs no extra model files.
    """

    requires_camera = True

    def __init__(self, min_face_fraction: float = 0.08) -> None:
        import cv2  # imported lazily so the rest of the app works without OpenCV

        self._cv2 = cv2
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self._min_face_fraction = min_face_fraction

    def predict(self, frame: Any) -> AttentionResult:
        cv2 = self._cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h = gray.shape[0]
        min_side = max(20, int(h * self._min_face_fraction))
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side)
        )
        found = len(faces) > 0
        return AttentionResult(
            label=Label.ATTENDING if found else Label.AWAY,
            confidence=1.0,
            face_detected=found,
        )

    def close(self) -> None:
        pass


class SimulatedDetector:
    """Camera-free detector whose output is set by hand (GUI toggle / tests).

    Useful for demoing the Pomodoro and alert flow without a webcam or model.
    """

    requires_camera = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._away = False

    @property
    def away(self) -> bool:
        with self._lock:
            return self._away

    @away.setter
    def away(self, value: bool) -> None:
        with self._lock:
            self._away = bool(value)

    def predict(self, frame: Any) -> AttentionResult:
        return AttentionResult(Label.AWAY if self.away else Label.ATTENDING)

    def close(self) -> None:
        pass


ALIASES = {
    "model": "focuscam.model_detector:TrainedModelDetector",
    "face_presence": "focuscam.attention:FacePresenceDetector",
    "baseline": "focuscam.attention:FacePresenceDetector",
    "simulated": "focuscam.attention:SimulatedDetector",
}


def load_detector(spec: str) -> AttentionDetector:
    """Instantiate a detector from an alias or a ``module:ClassName`` path."""
    target = ALIASES.get(spec, spec)
    if ":" not in target:
        raise ValueError(
            f"Detector '{spec}' must be an alias ({', '.join(ALIASES)}) "
            "or 'package.module:ClassName'"
        )
    module_name, _, attr = target.partition(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, attr)
    detector = cls()
    if not callable(getattr(detector, "predict", None)):
        raise TypeError(f"{target} has no predict(frame) method")
    return detector


def requires_camera(detector: Any) -> bool:
    return bool(getattr(detector, "requires_camera", True))
