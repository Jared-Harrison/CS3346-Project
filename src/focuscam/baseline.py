"""Face-presence baseline: the user is "attending" whenever a face is visible.

Usage:
    python -m focuscam.baseline data/raw/*.mp4

Writes data/predictions/face_presence/<session_id>.csv per video.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from focuscam.capture import DEFAULT_SAMPLE_FPS, iter_video_frames
from focuscam.schema import ATTENDING, AWAY, PREDICTION_COLUMNS, validate_predictions

MODEL_NAME = "face_presence"
DEFAULT_OUT_DIR = Path("data") / "predictions" / MODEL_NAME


class FacePresenceDetector:
    """OpenCV Haar-cascade frontal face detector."""

    def __init__(self, min_face_frac: float = 0.1):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load face cascade from {cascade_path}")
        self.min_face_frac = min_face_frac

    def face_visible(self, frame_bgr: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        min_side = max(20, int(min(gray.shape) * self.min_face_frac))
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
        return len(faces) > 0


def predict_video(
    path: str | Path,
    session_id: str | None = None,
    detector: FacePresenceDetector | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
) -> pd.DataFrame:
    """Per-second predictions; p_away is the fraction of sampled frames with no face."""
    detector = detector or FacePresenceDetector()
    session_id = session_id or Path(path).stem
    no_face: dict[int, list[bool]] = {}
    for t, frame in iter_video_frames(str(path), sample_fps):
        no_face.setdefault(int(t), []).append(not detector.face_visible(frame))

    rows = []
    for second in sorted(no_face):
        p_away = float(np.mean(no_face[second]))
        rows.append((session_id, second, p_away, AWAY if p_away > 0.5 else ATTENDING))
    return validate_predictions(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+", help="video files or glob patterns")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS)
    args = parser.parse_args()

    paths = [p for pattern in args.videos for p in (glob.glob(pattern) or [pattern])]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detector = FacePresenceDetector()
    for path in paths:
        df = predict_video(path, detector=detector, sample_fps=args.sample_fps)
        out_path = args.out_dir / f"{Path(path).stem}.csv"
        df.to_csv(out_path, index=False)
        print(f"{path}: {len(df)} s, {(df['pred_label'] == AWAY).mean():.1%} away -> {out_path}")


if __name__ == "__main__":
    main()
