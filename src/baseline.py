"""Face-presence baseline classifier for FocusCam.

Rule:
    face_present == 1 -> attending (0), P(away) = 0.0
    face_present == 0 -> away (1),      P(away) = 1.0
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


class FacePresenceBaseline:
    """Simple baseline predicting away iff no face is detected."""

    def predict_proba_frame(self, feat: Dict[str, float]) -> float:
        return 0.0 if int(feat.get("face_present", 0)) == 1 else 1.0

    def predict_frame(self, feat: Dict[str, float]) -> int:
        return 0 if int(feat.get("face_present", 0)) == 1 else 1

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        present = df["face_present"].to_numpy(dtype=int)
        return np.where(present == 1, 0.0, 1.0).astype(np.float64)

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        present = df["face_present"].to_numpy(dtype=int)
        return np.where(present == 1, 0, 1).astype(int)
