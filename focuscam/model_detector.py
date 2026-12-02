"""Attention detector backed by the trained FocusCam model in ``src/``.

Runs the same per-frame pipeline as ``src/app.py`` so the desktop app and the
offline evaluation agree:

    frame -> MediaPipe features (src.features.FeatureExtractor)
          -> optional neutral-posture calibration (src.features.NeutralCalibrator)
          -> P(away) from the frozen classifier (models/attention_clf.joblib)
          -> rolling-mean smoother with the tuned window/threshold (models/config.json)
          -> Label.AWAY / Label.ATTENDING

The detector smooths its own output (``self_smoothing = True``), so the app
runs its vote smoother in pass-through mode when this detector is loaded.

Frames are only held in RAM. A small annotated copy of the most recent frame
is kept for the on-screen camera view and replaced on every frame.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .attention import AttentionResult, Label

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "attention_clf.joblib"
DEFAULT_MODEL_CONFIG_PATH = REPO_ROOT / "models" / "config.json"
DEFAULT_LANDMARKER_PATH = REPO_ROOT / "models" / "face_landmarker.task"

# A gap longer than this between frames means the camera was released
# (break / pause), so the smoothing window starts fresh.
_RESET_GAP_SECONDS = 2.0
PREVIEW_WIDTH = 360


class TrainedModelDetector:
    requires_camera = True
    self_smoothing = True

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
        calibrate: Optional[bool] = None,
        calib_seconds: float = 4.0,
    ) -> None:
        # Imported lazily: these pull in mediapipe / sklearn / xgboost.
        import cv2

        from src.classifier import AttentionClassifier
        from src.features import FeatureExtractor, NeutralCalibrator
        from src.smoother import create_smoother

        self._cv2 = cv2
        self._NeutralCalibrator = NeutralCalibrator
        self.clf, cfg = AttentionClassifier.load(model_path, config_path)
        self.fps = float(cfg.get("fps", 5.0))
        self.window_sec = float(cfg.get("window_sec", 5.0))
        self.threshold = float(cfg.get("threshold", 0.6))
        self.smoother = create_smoother(
            smoother_type=cfg.get("smoother_type", "moving_window"),
            window_sec=self.window_sec,
            threshold=self.threshold,
            fps=self.fps,
        )
        self.extractor = FeatureExtractor(
            model_path=DEFAULT_LANDMARKER_PATH, running_mode="VIDEO"
        )
        self.calibrate = bool(cfg.get("calibrate", False)) if calibrate is None else calibrate
        self.calib_frames = max(1, int(round(calib_seconds * self.fps)))
        self._calib_samples: List[Dict[str, float]] = []
        self.calibrator: Any = None

        self._t0 = time.monotonic()
        self._last_frame_time: Optional[float] = None
        self._preview_lock = threading.Lock()
        self._preview: Any = None
        log.info(
            "Loaded %s model (window=%.1fs, threshold=%.2f, calibrate=%s)",
            getattr(self.clf, "model_type", "?"),
            self.window_sec,
            self.threshold,
            self.calibrate,
        )

    # --- AttentionDetector ---------------------------------------------------
    def predict(self, frame: Any) -> AttentionResult:
        now = time.monotonic()
        if self._last_frame_time is None or now - self._last_frame_time > _RESET_GAP_SECONDS:
            self.smoother.reset()
        self._last_frame_time = now

        feat = self.extractor.extract(frame, timestamp_ms=int((now - self._t0) * 1000))
        face = int(feat.get("face_present", 0)) == 1

        calibrating = self.calibrate and self.calibrator is None
        if calibrating and face:
            self._calib_samples.append(feat)
            if len(self._calib_samples) >= self.calib_frames:
                self.calibrator = self._NeutralCalibrator().fit_from_dicts(self._calib_samples)
                self._calib_samples = []
                log.info("Neutral posture calibrated: %s", self.calibrator.to_dict())
        if self.calibrator is not None and self.calibrator.is_fitted:
            feat = self.calibrator.transform_dict(feat)

        prob_away = self.clf.predict_proba_frame(feat)
        away, smoothed = self.smoother.update(prob_away)
        label = Label.AWAY if away else Label.ATTENDING

        self._update_preview(frame, label, smoothed, face, calibrating)
        confidence = smoothed if away else 1.0 - smoothed
        return AttentionResult(label=label, confidence=confidence, face_detected=face)

    def close(self) -> None:
        self.extractor.close()
        self.clear_preview()

    # --- on-screen camera view -----------------------------------------------
    def latest_preview(self) -> Any:
        """Most recent annotated RGB frame (downscaled numpy array) or None."""
        with self._preview_lock:
            return self._preview

    def clear_preview(self) -> None:
        with self._preview_lock:
            self._preview = None

    def _update_preview(
        self, frame: Any, label: Label, p_away: float, face: bool, calibrating: bool
    ) -> None:
        cv2 = self._cv2
        h, w = frame.shape[:2]
        scale = PREVIEW_WIDTH / float(w)
        small = cv2.resize(frame, (PREVIEW_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        small = cv2.flip(small, 1)  # mirror, like a selfie view

        if calibrating:
            text, color = "Calibrating - look at the screen", (0, 200, 255)
        elif label == Label.AWAY:
            text, color = "LOOKING AWAY", (60, 60, 230)
        else:
            text, color = "FOCUSED", (70, 180, 60)
        sub = f"P(away) {p_away:.2f} / {self.threshold:.2f}" + ("" if face else "  no face")

        cv2.rectangle(small, (0, 0), (small.shape[1], 46), (25, 25, 25), -1)
        cv2.putText(small, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.putText(
            small, sub, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA
        )
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1), color, 3)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        with self._preview_lock:
            self._preview = rgb
