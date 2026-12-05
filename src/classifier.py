"""Supervised and deterministic attention classifiers for FocusCam.

Handles:
- face_present == 0 -> immediately returns P(away) = 1.0
- face_present == 1 -> applies symmetric + enhanced feature engineering,
  imputation, StandardScaler, and LogisticRegression / MLPClassifier / FixedThresholdClassifier.
- joblib + JSON config persistence in models/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import CORE_FEATURE_COLS, EXTRA_FEATURE_COLS


def reflect_features_horizontal(df: pd.DataFrame) -> pd.DataFrame:
    """Return a horizontally mirrored copy of facial feature rows.

    Applies exact left-right image reflection under ``src.features`` conventions:
      - yaw -> -yaw
      - roll -> -roll
      - gaze_x -> 1.0 - gaze_x
      - look_side -> -look_side
    Vertical/symmetric cues (pitch, gaze_y, ear, blink, look_down) and labels
    are unchanged. Only rows with ``face_present == 1`` (or all rows if
    ``face_present`` is absent) are transformed.
    """
    mirrored = df.copy()
    if "face_present" in mirrored.columns:
        mask = mirrored["face_present"].to_numpy(dtype=int) == 1
    else:
        mask = np.ones(len(mirrored), dtype=bool)
    if not np.any(mask):
        return mirrored

    for col in ("yaw", "roll", "look_side"):
        if col in mirrored.columns:
            vals = mirrored[col].to_numpy(dtype=np.float64, copy=True)
            vals[mask] = -vals[mask]
            mirrored[col] = vals
    if "gaze_x" in mirrored.columns:
        vals = mirrored["gaze_x"].to_numpy(dtype=np.float64, copy=True)
        vals[mask] = 1.0 - vals[mask]
        mirrored["gaze_x"] = vals
    return mirrored


def augment_horizontal_reflection(df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate training rows with their exact horizontal left-right mirror."""
    return pd.concat([df, reflect_features_horizontal(df)], ignore_index=True)


class AttentionFeatureBuilder(BaseEstimator, TransformerMixin):
    """Transforms raw facial pose & gaze columns into model-ready features.

    Adds symmetric magnitude features (|yaw|, |pitch|, |roll|, |gaze_x - 0.5|,
    |gaze_y - 0.5|, max(0, -pitch)) so linear classifiers like LogisticRegression
    can properly separate bidirectional off-screen turns (left AND right) from
    center screen attention, plus optional EAR/blendshape features when present.
    """

    def __init__(self, use_enhanced: bool = True) -> None:
        self.use_enhanced = use_enhanced
        self.input_cols_: List[str] = []
        self.has_extra_: bool = False

    def fit(self, X: pd.DataFrame, y=None) -> "AttentionFeatureBuilder":
        df = self._ensure_df(X)
        self.has_extra_ = self.use_enhanced and all(
            c in df.columns for c in EXTRA_FEATURE_COLS
        )
        self.input_cols_ = list(CORE_FEATURE_COLS) + (
            list(EXTRA_FEATURE_COLS) if self.has_extra_ else []
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = self._ensure_df(X)
        yaw = df["yaw"].to_numpy(dtype=np.float64)
        pitch = df["pitch"].to_numpy(dtype=np.float64)
        roll = df["roll"].to_numpy(dtype=np.float64)
        gaze_x = df["gaze_x"].to_numpy(dtype=np.float64)
        gaze_y = df["gaze_y"].to_numpy(dtype=np.float64)

        cols = [
            yaw, # yaw is the rotation of the head around the vertical axis
            pitch, # pitch is the rotation of the head around the horizontal axis
            roll, # roll is the rotation of the head around the forward axis
            gaze_x, # gaze_x is the horizontal position of the eyes
            gaze_y, # gaze_y is the vertical position of the eyes
            np.abs(yaw),
            np.abs(pitch),
            np.abs(roll), 
            np.maximum(0.0, -pitch), 
            np.abs(gaze_x - 0.5),
            np.abs(gaze_y - 0.5),
        ]

        if self.has_extra_:
            ear = (
                df["ear"].to_numpy(dtype=np.float64)
                if "ear" in df.columns
                else np.full(len(df), np.nan)
            )
            blink = (
                df["blink"].to_numpy(dtype=np.float64)
                if "blink" in df.columns
                else np.full(len(df), np.nan)
            )
            look_down = (
                df["look_down"].to_numpy(dtype=np.float64)
                if "look_down" in df.columns
                else np.full(len(df), np.nan)
            )
            look_side = (
                df["look_side"].to_numpy(dtype=np.float64)
                if "look_side" in df.columns
                else np.full(len(df), np.nan)
            )
            cols.extend([ear, blink, look_down, look_side, np.abs(look_side)])

        return np.column_stack(cols)

    @staticmethod
    def _ensure_df(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("AttentionFeatureBuilder expects a pandas DataFrame.")


class FixedThresholdClassifier:
    """Deterministic fallback classifier based on geometric pose & gaze cutoffs.

    Converts excess over yaw/pitch/gaze cutoffs into a smooth probability in [0, 1]
    so it works seamlessly with MovingWindowSmoother and HMMSmoother.
    """

    def __init__(
        self,
        max_abs_yaw: float = 20.0,
        min_pitch: float = -16.0,
        max_gaze_y: float = 0.68,
        max_abs_gaze_x: float = 0.22,
        min_look_down: float = 0.58,
    ) -> None:
        self.max_abs_yaw = max_abs_yaw
        self.min_pitch = min_pitch
        self.max_gaze_y = max_gaze_y
        self.max_abs_gaze_x = max_abs_gaze_x
        self.min_look_down = min_look_down

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "FixedThresholdClassifier":
        return self

    def _score_row(self, row: Dict[str, float]) -> float:
        margins: List[float] = []

        yaw = float(row.get("yaw", float("nan")))
        if not math.isnan(yaw):
            margins.append((abs(yaw) - self.max_abs_yaw) / 6.0)

        pitch = float(row.get("pitch", float("nan")))
        if not math.isnan(pitch):
            margins.append((self.min_pitch - pitch) / 5.0)

        gaze_y = float(row.get("gaze_y", float("nan")))
        if not math.isnan(gaze_y):
            margins.append((gaze_y - self.max_gaze_y) / 0.08)

        gaze_x = float(row.get("gaze_x", float("nan")))
        if not math.isnan(gaze_x):
            margins.append((abs(gaze_x - 0.5) - self.max_abs_gaze_x) / 0.08)

        look_down = float(row.get("look_down", float("nan")))
        if not math.isnan(look_down):
            margins.append((look_down - self.min_look_down) / 0.12)

        if not margins:
            return 1.0
        max_margin = float(np.clip(max(margins), -10.0, 10.0))
        return float(1.0 / (1.0 + math.exp(-max_margin)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.array(
            [self._score_row(row) for row in X.to_dict(orient="records")],
            dtype=np.float64,
        )
        return np.column_stack([1.0 - probs, probs])


class AttentionClassifier:
    """Unified FocusCam classifier wrapping face_present guard + sklearn pipeline."""

    def __init__(
        self,
        model_type: str = "logreg",
        use_enhanced: bool = True,
        hyperparams: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        mirror_augment: bool = False,
    ) -> None:
        self.model_type = model_type.lower()
        self.use_enhanced = use_enhanced
        self.hyperparams = dict(hyperparams or {})
        self.random_state = random_state
        self.mirror_augment = bool(mirror_augment)
        self.pipeline_: Any = None
        self.feature_cols_: List[str] = []

    def _build_pipeline(self, n_samples: int, scale_pos_weight: float = 1.0) -> Any:
        if self.model_type == "threshold":
            return FixedThresholdClassifier(**self.hyperparams)

        if self.model_type == "logreg":
            params = {
                "class_weight": "balanced",
                "max_iter": 1000,
                "C": 1.0,
                "random_state": self.random_state,
            }
            params.update(self.hyperparams)
            estimator = LogisticRegression(**params)
        elif self.model_type == "mlp":
            params = {
                "hidden_layer_sizes": (32, 16),
                "early_stopping": n_samples >= 50,
                "max_iter": 300,
                "alpha": 1e-3,
                "random_state": self.random_state,
            }
            params.update(self.hyperparams)
            estimator = MLPClassifier(**params)
        elif self.model_type == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:
                raise ImportError(
                    "xgboost is not installed. Run `pip install xgboost` to use model_type='xgb'."
                ) from exc
            params = {
                "n_estimators": 150,
                "max_depth": 3,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "min_child_weight": 10,
                "scale_pos_weight": float(scale_pos_weight),
                "eval_metric": "logloss",
                "n_jobs": -1,
                "random_state": self.random_state,
            }
            params.update(self.hyperparams)
            estimator = XGBClassifier(**params)
        else:
            raise ValueError(
                f"Unknown model_type '{self.model_type}'. Choose 'logreg', 'mlp', 'xgb', or 'threshold'."
            )

        return Pipeline(
            [
                ("features", AttentionFeatureBuilder(use_enhanced=self.use_enhanced)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", estimator),
            ]
        )

    def fit(self, df: pd.DataFrame, label_col: str = "label") -> "AttentionClassifier":
        """Train on rows where face_present == 1 (optionally with horizontal reflection)."""
        present_df = df[df["face_present"] == 1].copy()
        if present_df.empty:
            raise ValueError("No rows with face_present == 1 available for training.")

        if self.mirror_augment and self.model_type != "threshold":
            present_df = augment_horizontal_reflection(present_df)

        y = present_df[label_col].to_numpy(dtype=int)
        if self.model_type != "threshold" and len(np.unique(y)) < 2:
            raise ValueError(
                "Training data must contain both attending (0) and away (1) examples "
                "with face_present == 1."
            )

        self.feature_cols_ = [
            c
            for c in (CORE_FEATURE_COLS + EXTRA_FEATURE_COLS)
            if c in present_df.columns
        ]
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        scale_pos_weight = float(n_neg / max(n_pos, 1))
        self.pipeline_ = self._build_pipeline(len(present_df), scale_pos_weight=scale_pos_weight)
        self.pipeline_.fit(present_df[self.feature_cols_], y)
        return self

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Return P(away) for every row in df; face_present == 0 -> 1.0."""
        if self.pipeline_ is None:
            raise RuntimeError("AttentionClassifier must be fitted before prediction.")

        probs = np.ones(len(df), dtype=np.float64)
        present_mask = df["face_present"].to_numpy(dtype=int) == 1
        if np.any(present_mask):
            sub_df = df.loc[present_mask].copy()
            # Ensure expected columns exist (fill missing optional columns with NaN)
            for col in self.feature_cols_:
                if col not in sub_df.columns:
                    sub_df[col] = np.nan
            p_away = self.pipeline_.predict_proba(sub_df[self.feature_cols_])[:, 1]
            probs[present_mask] = np.clip(p_away, 0.0, 1.0)
        return probs

    def predict_proba_frame(self, feat: Dict[str, float]) -> float:
        """Return P(away) for a single frame feature dict."""
        if int(feat.get("face_present", 0)) != 1:
            return 1.0
        row_df = pd.DataFrame([feat])
        return float(self.predict_proba_df(row_df)[0])

    def save(
        self,
        model_path: str | Path = Path("models/attention_clf.joblib"),
        config_path: str | Path = Path("models/config.json"),
        config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Path, Path]:
        m_path = Path(model_path)
        c_path = Path(config_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, m_path)

        payload = {
            "model_type": self.model_type,
            "use_enhanced": self.use_enhanced,
            "mirror_augment": self.mirror_augment,
            "hyperparams": self.hyperparams,
            "feature_cols": self.feature_cols_,
        }
        if config:
            payload.update(config)
        c_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return m_path, c_path

    @classmethod
    def load(
        cls,
        model_path: str | Path = Path("models/attention_clf.joblib"),
        config_path: str | Path = Path("models/config.json"),
    ) -> Tuple["AttentionClassifier", Dict[str, Any]]:
        m_path = Path(model_path)
        c_path = Path(config_path)
        if not m_path.exists():
            raise FileNotFoundError(f"Frozen model not found: {m_path}")
        clf = joblib.load(m_path)
        config: Dict[str, Any] = {}
        if c_path.exists():
            config = json.loads(c_path.read_text(encoding="utf-8"))
        return clf, config
