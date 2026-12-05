"""Shared facial geometry, eye-gaze, and blendshape feature extractor for FocusCam.

Used identically by the offline batch extractor (scripts/extract_batch.py) and
the live Pomodoro runtime app (src/app.py) to prevent training-serving skew.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)
from scipy.spatial.transform import Rotation

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models") / "face_landmarker.task"

CORE_FEATURE_COLS = ["yaw", "pitch", "roll", "gaze_x", "gaze_y"]
EXTRA_FEATURE_COLS = ["ear", "blink", "look_down", "look_side"]
ENHANCED_FEATURE_COLS = CORE_FEATURE_COLS + EXTRA_FEATURE_COLS
CALIBRATABLE_COLS = list(CORE_FEATURE_COLS)

CSV_COLUMNS = [
    "person_id",
    "session_id",
    "frame_idx",
    "second",
    "face_present",
    *ENHANCED_FEATURE_COLS,
    "label",
]

# 6 rigid facial landmarks for cv2.solvePnP fallback:
# nose tip (1), chin (199), left eye outer (33), right eye outer (263),
# left mouth corner (61), right mouth corner (291).
_PNP_LANDMARK_IDS = (1, 199, 33, 263, 61, 291)
_PNP_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye outer corner
        (43.3, 32.7, -26.0),      # Right eye outer corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1),     # Right mouth corner
    ],
    dtype=np.float64,
)

# MediaPipe 478-point landmark indices for iris and eye geometry
_LEFT_IRIS = 468
_RIGHT_IRIS = 473
_LEFT_OUTER, _LEFT_INNER = 33, 133
_LEFT_UPPER, _LEFT_LOWER = 159, 145
_RIGHT_INNER, _RIGHT_OUTER = 362, 263
_RIGHT_UPPER, _RIGHT_LOWER = 386, 374


def ensure_face_landmarker_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Download the MediaPipe face_landmarker.task bundle if missing."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".task.tmp")
    print(f"[FocusCam] Downloading MediaPipe FaceLandmarker bundle to {path}...")
    try:
        urlretrieve(model_url, tmp_path)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    print(f"[FocusCam] Model downloaded ({path.stat().st_size / 1e6:.2f} MB).")
    return path


def _empty_features() -> Dict[str, float]:
    """Feature dictionary returned when no face is detected."""
    return {
        "face_present": 0,
        "yaw": float("nan"),
        "pitch": float("nan"),
        "roll": float("nan"),
        "gaze_x": float("nan"),
        "gaze_y": float("nan"),
        "ear": float("nan"),
        "blink": float("nan"),
        "look_down": float("nan"),
        "look_side": float("nan"),
    }


def _euler_from_transformation_matrix(mat4x4: np.ndarray) -> tuple[float, float, float]:
    """Decompose MediaPipe 4x4 facial transformation matrix into (pitch, yaw, roll) degrees.

    MediaPipe camera coordinates: +X right (viewer), +Y up, +Z toward camera.
    Returns:
        pitch: degrees (negative = looking down, positive = looking up)
        yaw:   degrees (negative = turning left, positive = turning right)
        roll:  degrees (head tilt around optical axis)
    """
    rot = np.asarray(mat4x4, dtype=np.float64)[:3, :3]
    # Orthogonalize via SVD in case of numerical drift/scaling in the matrix
    u, _, vt = np.linalg.svd(rot)
    rot_clean = u @ vt
    if np.linalg.det(rot_clean) < 0:
        u[:, -1] *= -1
        rot_clean = u @ vt
    # Intrinsic XYZ -> (pitch around X, yaw around Y, roll around Z).
    # Under MediaPipe's +Y up / +Z toward-camera convention, positive X-rotation
    # tilts the +Z nose vector toward -Y (down), so we negate pitch so that:
    #   pitch < 0 => looking down, pitch > 0 => looking up.
    pitch_raw, yaw, roll = Rotation.from_matrix(rot_clean).as_euler("xyz", degrees=True)
    return float(-pitch_raw), float(yaw), float(roll)


def _euler_from_solve_pnp(
    landmarks: Sequence,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float]:
    """Fallback head-pose estimator via cv2.solvePnP using 6 rigid landmarks."""
    image_points = np.array(
        [
            (landmarks[idx].x * img_w, landmarks[idx].y * img_h)
            for idx in _PNP_LANDMARK_IDS
        ],
        dtype=np.float64,
    )
    focal_length = float(img_w)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, img_w / 2.0],
            [0.0, focal_length, img_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    success, rvec, _ = cv2.solvePnP(
        _PNP_MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return float("nan"), float("nan"), float("nan")
    rmat, _ = cv2.Rodrigues(rvec)
    # Convert OpenCV camera convention (+Y down, +Z forward) to (+Y up, +Z toward camera)
    flip = np.diag([1.0, -1.0, -1.0])
    rmat_mp = flip @ rmat @ flip
    pitch_raw, yaw, roll = Rotation.from_matrix(rmat_mp).as_euler("xyz", degrees=True)
    return float(-pitch_raw), float(yaw), float(roll)


def _eye_gaze_and_ear(
    landmarks: Sequence,
    outer_idx: int,
    inner_idx: int,
    upper_idx: int,
    lower_idx: int,
    iris_idx: int,
    left_to_right: bool,
) -> tuple[float, float, float]:
    """Compute roll-invariant normalized (gaze_x, gaze_y, ear) for a single eye.

    Projects the iris center onto the local eye coordinate frame defined by the
    eye corners so head roll does not corrupt gaze ratios.
    """
    p_outer = np.array([landmarks[outer_idx].x, landmarks[outer_idx].y], dtype=np.float64)
    p_inner = np.array([landmarks[inner_idx].x, landmarks[inner_idx].y], dtype=np.float64)
    p_upper = np.array([landmarks[upper_idx].x, landmarks[upper_idx].y], dtype=np.float64)
    p_lower = np.array([landmarks[lower_idx].x, landmarks[lower_idx].y], dtype=np.float64)
    p_iris = np.array([landmarks[iris_idx].x, landmarks[iris_idx].y], dtype=np.float64)

    # Ensure horizontal axis runs left -> right in image coordinates for both eyes
    p_left, p_right = (p_outer, p_inner) if left_to_right else (p_inner, p_outer)
    horiz_vec = p_right - p_left
    eye_width = float(np.linalg.norm(horiz_vec))
    if eye_width < 1e-6:
        return float("nan"), float("nan"), float("nan")

    u_x = horiz_vec / eye_width
    # Downward unit normal in image coordinates (+Y is down)
    u_y = np.array([-u_x[1], u_x[0]], dtype=np.float64)
    if np.dot(u_y, p_lower - p_upper) < 0:
        u_y = -u_y

    gaze_x = float(np.dot(p_iris - p_left, u_x) / eye_width)

    eye_height = float(np.dot(p_lower - p_upper, u_y))
    ear = float(max(eye_height, 0.0) / eye_width)
    if eye_height < 1e-5:
        gaze_y = 0.5
    else:
        gaze_y = float(np.dot(p_iris - p_upper, u_y) / eye_height)

    gaze_x = float(np.clip(gaze_x, -0.5, 1.5))
    gaze_y = float(np.clip(gaze_y, -0.5, 1.5))
    return gaze_x, gaze_y, ear


def _extract_blendshape_features(blendshapes: Optional[Sequence]) -> tuple[float, float, float]:
    """Extract (blink, look_down, look_side) from MediaPipe face blendshapes."""
    if not blendshapes:
        return float("nan"), float("nan"), float("nan")
    scores = {cat.category_name: float(cat.score) for cat in blendshapes}
    blink = 0.5 * (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0))
    look_down = 0.5 * (
        scores.get("eyeLookDownLeft", 0.0) + scores.get("eyeLookDownRight", 0.0)
    )
    # Signed horizontal gaze: positive = looking right in image, negative = looking left
    look_right = 0.5 * (
        scores.get("eyeLookInLeft", 0.0) + scores.get("eyeLookOutRight", 0.0)
    )
    look_left = 0.5 * (
        scores.get("eyeLookOutLeft", 0.0) + scores.get("eyeLookInRight", 0.0)
    )
    look_side = float(look_right - look_left)
    return float(blink), float(look_down), look_side


class NeutralCalibrator:
    """Optional lightweight neutral posture baseline (3-5s calibration).

    Computes median neutral values for the 5 geometric pose/gaze features
    (yaw, pitch, roll, gaze_x, gaze_y) and re-centers future frames to
    (0, 0, 0, 0.5, 0.5). Leaving EAR and blendshapes unshifted avoids
    injecting startup blink/settle noise into already-normalized eye cues.
    """

    TARGET_NEUTRAL = {
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "gaze_x": 0.5,
        "gaze_y": 0.5,
    }

    def __init__(self, offsets: Optional[Dict[str, float]] = None) -> None:
        self.offsets: Dict[str, float] = dict(offsets) if offsets else {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.offsets)

    def fit_from_dicts(self, feature_dicts: Iterable[Dict[str, float]]) -> "NeutralCalibrator":
        valid = [f for f in feature_dicts if f.get("face_present", 0) == 1]
        if not valid:
            self.offsets = {}
            return self
        offsets: Dict[str, float] = {}
        for col in CALIBRATABLE_COLS:
            vals = [
                float(f[col])
                for f in valid
                if col in f and not math.isnan(float(f[col]))
            ]
            if vals:
                offsets[col] = float(np.median(vals) - self.TARGET_NEUTRAL[col])
            else:
                offsets[col] = 0.0
        self.offsets = offsets
        return self

    def transform_dict(self, feat: Dict[str, float]) -> Dict[str, float]:
        if not self.offsets or feat.get("face_present", 0) != 1:
            return dict(feat)
        out = dict(feat)
        for col, offset in self.offsets.items():
            if col in out and not math.isnan(float(out[col])):
                out[col] = float(out[col]) - offset
        return out

    def to_dict(self) -> Dict[str, float]:
        return dict(self.offsets)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, float]]) -> "NeutralCalibrator":
        return cls(offsets=data)


def reflect_feature_dict(feat: Dict[str, float]) -> Dict[str, float]:
    """Return a horizontally mirrored copy of a single-frame feature dict.

    Matches the exact left-right camera reflection conventions of this module:
      - yaw -> -yaw
      - roll -> -roll
      - gaze_x -> 1.0 - gaze_x
      - look_side -> -look_side
    Vertical/symmetric features (pitch, gaze_y, ear, blink, look_down) and
    face_present/label fields are preserved unchanged.
    """
    out = dict(feat)
    if int(out.get("face_present", 0)) != 1:
        return out
    for col in ("yaw", "roll", "look_side"):
        if col in out and not math.isnan(float(out[col])):
            out[col] = -float(out[col])
    if "gaze_x" in out and not math.isnan(float(out["gaze_x"])):
        out["gaze_x"] = 1.0 - float(out["gaze_x"])
    return out


class FeatureExtractor:
    """MediaPipe FaceLandmarker wrapper producing head-pose, gaze, and EAR features."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        running_mode: str = "VIDEO",
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        auto_download: bool = True,
    ) -> None:
        self.model_path = (
            ensure_face_landmarker_model(model_path)
            if auto_download
            else Path(model_path)
        )
        self._running_mode_str = running_mode.upper()
        if self._running_mode_str not in ("VIDEO", "IMAGE"):
            raise ValueError("running_mode must be 'VIDEO' or 'IMAGE'")
        self._min_detection_confidence = min_detection_confidence
        self._min_presence_confidence = min_presence_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._last_timestamp_ms = -1
        self._landmarker: Optional[FaceLandmarker] = None
        self._create_landmarker()

    def _create_landmarker(self) -> None:
        mode = (
            RunningMode.VIDEO
            if self._running_mode_str == "VIDEO"
            else RunningMode.IMAGE
        )
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=self._min_detection_confidence,
            min_face_presence_confidence=self._min_presence_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def reset(self) -> None:
        """Reset internal video tracker state (call between separate videos)."""
        self.close()
        self._create_landmarker()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FeatureExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def extract(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> Dict[str, float]:
        """Extract facial geometry, iris gaze ratios, EAR, and gaze blendshapes.

        Args:
            frame_bgr: OpenCV BGR frame (H, W, 3).
            timestamp_ms: Optional monotonic frame timestamp in milliseconds
                (used in VIDEO mode; auto-incremented by 200ms if omitted).
        """
        if self._landmarker is None:
            raise RuntimeError("FeatureExtractor has been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            return _empty_features()

        img_h, img_w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self._running_mode_str == "VIDEO":
            if timestamp_ms is None:
                ts = self._last_timestamp_ms + 200 if self._last_timestamp_ms >= 0 else 0
            else:
                ts = int(timestamp_ms)
                if ts <= self._last_timestamp_ms:
                    ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return _empty_features()

        landmarks = result.face_landmarks[0]

        # Head pose: prefer 4x4 facial transformation matrix, fall back to solvePnP
        if result.facial_transformation_matrixes:
            pitch, yaw, roll = _euler_from_transformation_matrix(
                result.facial_transformation_matrixes[0]
            )
        else:
            pitch, yaw, roll = _euler_from_solve_pnp(landmarks, img_w, img_h)

        # Eye gaze and Eye Aspect Ratio (requires 478 landmarks with iris)
        if len(landmarks) > _RIGHT_IRIS:
            lx, ly, l_ear = _eye_gaze_and_ear(
                landmarks,
                _LEFT_OUTER,
                _LEFT_INNER,
                _LEFT_UPPER,
                _LEFT_LOWER,
                _LEFT_IRIS,
                left_to_right=True,
            )
            rx, ry, r_ear = _eye_gaze_and_ear(
                landmarks,
                _RIGHT_OUTER,
                _RIGHT_INNER,
                _RIGHT_UPPER,
                _RIGHT_LOWER,
                _RIGHT_IRIS,
                left_to_right=False,
            )
            gaze_x = float(np.nanmean([lx, rx]))
            gaze_y = float(np.nanmean([ly, ry]))
            ear = float(np.nanmean([l_ear, r_ear]))
        else:
            gaze_x = float("nan")
            gaze_y = float("nan")
            ear = float("nan")

        blendshapes = result.face_blendshapes[0] if result.face_blendshapes else None
        blink, look_down, look_side = _extract_blendshape_features(blendshapes)

        return {
            "face_present": 1,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "ear": ear,
            "blink": blink,
            "look_down": look_down,
            "look_side": look_side,
        }
